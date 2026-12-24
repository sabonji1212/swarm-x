import json
import os
import re
import time
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from ai.local_llm import _detect_language, ollama_generate_json

try:
    from google import genai
    from google.genai import types
except Exception:  # pragma: no cover
    genai = None
    types = None

GEMINI_MODEL = os.environ.get("SWARMX_GEMINI_MODEL", "gemini-2.5-flash")


class CommanderDirective(BaseModel):
    action: str = Field(
        description=(
            "One of: assign_sector, recall_to_bay, hold_position, resume_exploration, "
            "dispatch_rescue, set_policy, set_competitive, add_no_go_zone, "
            "clear_tactical_marks, fleet_control, focus_robot, explain_rover, inject_chaos"
        )
    )
    sector: Optional[str] = Field(
        default=None,
        description="north, south, east, west, north_east, north_west, south_east, south_west, center, or hazard",
    )
    count: Optional[int] = Field(default=None, description="Optional number of rovers (1..16)")
    role_filter: Optional[str] = Field(
        default=None,
        description="Optional class/role filter: scout, mapper, medic, relay, or all",
    )
    except_relays: bool = Field(default=False, description="Keep relay nodes stationed when recalling")
    survivor_id: Optional[str] = Field(default=None, description="Optional SURV-1..SURV-6")
    policy: Optional[str] = Field(default=None, description="voronoi_astar, rl_policy, greedy, or plugin:<name>")
    competitive_enabled: Optional[bool] = Field(default=None)
    alpha_policy: Optional[str] = Field(default=None, description="Team Alpha policy in competitive mode")
    beta_policy: Optional[str] = Field(default=None, description="Team Beta policy in competitive mode")
    radius_m: Optional[float] = Field(default=None, description="No-go zone radius in meters")
    command: Optional[str] = Field(
        default=None,
        description="start, pause, reset, recover_all, fault_all, fault_robot, recover_robot",
    )
    robot_id: Optional[int] = Field(default=None, description="Target rover ID 0..15")
    question: Optional[str] = Field(default=None, description="Explainable Q&A question for explain_rover")


class MissionCommanderPlan(BaseModel):
    summary: str = Field(description="Concise tactical confirmation message to the operator")
    radio_callout: Optional[str] = Field(default=None, description="Short tactical radio voice callout")
    directives: List[CommanderDirective] = Field(
        default_factory=list,
        description="Ordered list of structured swarm commands to execute",
    )


SECTOR_PATTERNS = [
    ("north_east", r"\b(north[\s\-]?east|northeast|nord[\s\-]?est|ne\b|top[\s\-]?right|upper[\s\-]?right|haut[\s\-]?droite)"),
    ("north_west", r"\b(north[\s\-]?west|northwest|nord[\s\-]?ouest|nw\b|no\b|top[\s\-]?left|upper[\s\-]?left|haut[\s\-]?gauche)"),
    ("south_east", r"\b(south[\s\-]?east|southeast|sud[\s\-]?est|se\b|bottom[\s\-]?right|lower[\s\-]?right|bas[\s\-]?droite)"),
    ("south_west", r"\b(south[\s\-]?west|southwest|sud[\s\-]?ouest|sw\b|so\b|bottom[\s\-]?left|lower[\s\-]?left|bas[\s\-]?gauche)"),
    ("north", r"\b(north|nord|top\b|upper\b)"),
    ("south", r"\b(south|sud|bottom\b|lower\b)"),
    ("east", r"\b(east|est\b|right\b|droite\b)"),
    ("west", r"\b(west|ouest|left\b|gauche\b)"),
    ("center", r"\b(center|centre|middle|milieu|atrium|core)\b"),
]


def _extract_sector(text_lower: str) -> Optional[str]:
    if any(w in text_lower for w in ("hazard", "gas", "gaz", "plume", "haz-1", "haz1", "toxique", "danger")):
        return "hazard"
    for name, pat in SECTOR_PATTERNS:
        if re.search(pat, text_lower):
            return name
    return None


def _extract_role_filter(text_lower: str) -> Optional[str]:
    if "scout" in text_lower or "éclaireur" in text_lower or "eclaireur" in text_lower:
        return "scout"
    if "mapper" in text_lower or "cartograph" in text_lower:
        return "mapper"
    if "medic" in text_lower or "médic" in text_lower or "secour" in text_lower:
        return "medic"
    if (
        ("relay" in text_lower or "relais" in text_lower)
        and "except relay" not in text_lower
        and "keep relay" not in text_lower
        and "sauf relais" not in text_lower
        and "sauf les relais" not in text_lower
    ):
        return "relay"
    return None


def _extract_count(text_lower: str) -> Optional[int]:
    m = re.search(r"\b(\d{1,2})\s*(rovers?|robots?|units?|unités?|scouts?|mappers?|medics?)\b", text_lower)
    if m:
        return max(1, min(16, int(m.group(1))))
    word_map = {
        "one": 1, "un": 1, "une": 1,
        "two": 2, "deux": 2,
        "three": 3, "trois": 3,
        "four": 4, "quatre": 4,
        "five": 5, "cinq": 5,
        "six": 6,
    }
    for word, val in word_map.items():
        if re.search(rf"\b{word}\s+(rovers?|robots?|units?|unités?|scouts?|mappers?|medics?)\b", text_lower):
            return val
    return None


def _extract_robot_id(text_lower: str) -> Optional[int]:
    m = re.search(r"\b(?:rover|robot|unit|r)[\s_#-]*(\d{1,2})\b", text_lower)
    if m:
        val = int(m.group(1))
        if 0 <= val <= 15:
            return val
    return None


def parse_nl_command_offline(text: str) -> MissionCommanderPlan:
    """Bilingual (EN/FR) deterministic zero-latency tactical NLP parser ($0.00)."""
    raw = text.strip()
    low = raw.lower()
    lang = _detect_language(raw)
    directives: List[CommanderDirective] = []
    notes: List[str] = []

    # 0. Explainable AI ("Why did R4 do that?" / "Pourquoi R4...")
    if any(k in low for k in ("why ", "pourquoi", "explain", "explique", "what is r", "que fait r", "status of r", "statut de r")):
        rid = _extract_robot_id(low)
        if rid is not None:
            directives.append(CommanderDirective(action="explain_rover", robot_id=rid, question=raw))
            msg = f"Analyse de R{rid} demandée." if lang == "fr" else f"Analyzing R{rid} telemetry."
            return MissionCommanderPlan(summary=msg, radio_callout=msg, directives=directives)

    # 0b. Inject Chaos resilience stress-test
    if any(k in low for k in ("inject chaos", "injecte chaos", "injecter le chaos", "chaos mode", "stress test", "aftershock")):
        directives.append(CommanderDirective(action="inject_chaos"))
        msg = (
            "Scénario CHAOS injecté : pannes + effondrement + brouillage."
            if lang == "fr"
            else "Chaos scenario injected: rover faults + rubble collapse + comms shock."
        )
        notes.append(msg)

    # 0c. Camera / POV Focus
    if any(k in low for k in ("focus ", "follow ", "track ", "camera on", "caméra sur", "suis ", "regarde ")):
        rid = _extract_robot_id(low)
        if rid is not None:
            directives.append(CommanderDirective(action="focus_robot", robot_id=rid))
            notes.append(f"Caméra verrouillée sur R{rid}" if lang == "fr" else f"Camera spotlight locked on R{rid}")

    # 1. Competitive mode
    if any(k in low for k in ("competitive", "compétitif", "versus", "vs mode", "two teams", "team alpha", "head to head", "head-to-head")):
        disable = any(k in low for k in ("stop competitive", "disable competitive", "exit competitive", "single team", "coop"))
        a_pol = "voronoi_astar"
        b_pol = "greedy" if "greedy" in low else "rl_policy"
        directives.append(
            CommanderDirective(
                action="set_competitive",
                competitive_enabled=not disable,
                alpha_policy=a_pol,
                beta_policy=b_pol,
            )
        )
        notes.append(
            "Disabled competitive mode (unified coop fleet)"
            if disable
            else f"Started Competitive Mode: Team Alpha ({a_pol}) vs Team Beta ({b_pol})"
        )

    # 2. Policy switching
    if not any(d.action == "set_competitive" for d in directives):
        if any(k in low for k in ("rl policy", "reinforcement", "neural policy", "use rl", "switch to rl", "politique rl")):
            directives.append(CommanderDirective(action="set_policy", policy="rl_policy"))
            notes.append("Switched frontier planner to RL Neural Policy")
        elif any(k in low for k in ("greedy policy", "use greedy", "switch to greedy")):
            directives.append(CommanderDirective(action="set_policy", policy="greedy"))
            notes.append("Switched frontier planner to Greedy Frontier Policy")
        elif any(k in low for k in ("voronoi", "astar policy", "default policy", "standard policy")):
            directives.append(CommanderDirective(action="set_policy", policy="voronoi_astar"))
            notes.append("Switched frontier planner to Voronoi + A* Policy")

    # 3. Fleet control (start / pause / reset / recover / fault)
    if re.search(r"\b(recover all|restore all|fix all|revive all|répare tous|repare tous|récupère tous)\b", low):
        directives.append(CommanderDirective(action="fleet_control", command="recover_all"))
        notes.append("Tous les robots réparés" if lang == "fr" else "Recovered all faulted rovers")
    elif re.search(r"\b(fault all|disable all|kill all|panne générale|coupe tous)\b", low):
        directives.append(CommanderDirective(action="fleet_control", command="fault_all"))
        notes.append("Flotte mise en panne" if lang == "fr" else "Faulted entire fleet")
    else:
        m_fault = re.search(r"\b(fault|disable|stop|panne|coupe)\s+(?:rover|robot|r)[\s_#-]*(\d{1,2})\b", low)
        m_rec = re.search(r"\b(recover|restore|fix|revive|répare|repare|récupère)\s+(?:rover|robot|r)[\s_#-]*(\d{1,2})\b", low)
        if m_fault:
            rid = int(m_fault.group(2))
            directives.append(CommanderDirective(action="fleet_control", command="fault_robot", robot_id=rid))
            notes.append(f"Panne injectée sur R{rid}" if lang == "fr" else f"Injected fault on R{rid}")
        if m_rec:
            rid = int(m_rec.group(2))
            directives.append(CommanderDirective(action="fleet_control", command="recover_robot", robot_id=rid))
            notes.append(f"R{rid} remis en service" if lang == "fr" else f"Recovered R{rid}")

    if re.search(r"\b(pause sim|pause mission|freeze sim|mets en pause|pause)\b", low) and not directives:
        directives.append(CommanderDirective(action="fleet_control", command="pause"))
        notes.append("Simulation en pause" if lang == "fr" else "Paused simulation")
    elif re.search(r"\b(start sim|start mission|démarre|demarre|lance la mission)\b", low) and not directives:
        directives.append(CommanderDirective(action="fleet_control", command="start"))
        notes.append("Mission démarrée" if lang == "fr" else "Started mission")
    elif re.search(r"\b(reset sim|reset mission|restart mission|réinitialise|reinitialise)\b", low):
        directives.append(CommanderDirective(action="fleet_control", command="reset"))
        notes.append("Mission réinitialisée" if lang == "fr" else "Reset mission")

    # 4. Recall to command bay
    if any(k in low for k in ("pull everyone back", "pull back", "recall", "return to bay", "retreat", "come back", "rappelle", "retour base", "repli")):
        exc_relays = any(k in low for k in ("except relay", "keep relay", "leave relay", "sauf relais", "sauf les relais", "garde les relais"))
        role_f = _extract_role_filter(low)
        directives.append(
            CommanderDirective(
                action="recall_to_bay",
                except_relays=exc_relays,
                role_filter=role_f,
            )
        )
        if lang == "fr":
            notes.append(
                f"Rappel {'des ' + role_f + 's' if role_f else 'de la flotte'} vers la base"
                + (" (relais maintenus)" if exc_relays else "")
            )
        else:
            notes.append(
                f"Recalling {'all ' + role_f + 's' if role_f else 'fleet'} to Command Bay"
                + (" (keeping relays stationed)" if exc_relays else "")
            )

    # 5. Hold position
    elif any(k in low for k in ("hold position", "hold all", "standby", "stay put", "maintiens", "halte", "restez sur place")):
        role_f = _extract_role_filter(low)
        directives.append(CommanderDirective(action="hold_position", role_filter=role_f))
        notes.append(
            f"Maintien de position ({role_f or 'toutes unités'})"
            if lang == "fr"
            else f"Holding position for {role_f or 'all active'} units"
        )

    # 6. Clear no-go / priority marks or resume normal exploration
    if any(k in low for k in ("clear no-go", "clear nogo", "clear waypoints", "clear marks", "remove zones", "efface les zones")):
        directives.append(CommanderDirective(action="clear_tactical_marks"))
        notes.append("Zones tactiques effacées" if lang == "fr" else "Cleared priority waypoints and no-go zones")

    if any(k in low for k in ("resume exploration", "normal exploration", "resume normal", "release orders", "clear orders", "free roam", "reprends l'exploration", "reprendre")):
        directives.append(CommanderDirective(action="resume_exploration"))
        notes.append("Exploration autonome reprise" if lang == "fr" else "Resumed autonomous swarm exploration")

    # 7. No-go zones / avoid hazard
    if any(k in low for k in ("avoid", "no-go", "no go", "block off", "stay away from", "exclude", "évite", "evite", "zone interdite")):
        sec = _extract_sector(low) or "hazard"
        m_rad = re.search(r"(\d+(?:\.\d+)?)\s*(?:m\b|meters?\b|mètres?\b)", low)
        rad = float(m_rad.group(1)) if m_rad else 3.0
        directives.append(CommanderDirective(action="add_no_go_zone", sector=sec, radius_m=rad))
        notes.append(
            f"Zone interdite {rad:.1f}m placée sur {sec.replace('_', ' ')}"
            if lang == "fr"
            else f"Placed {rad:.1f}m No-Go Zone around {sec.replace('_', ' ')}"
        )

    # 8. Dispatch rescue / extract survivor
    if any(k in low for k in ("rescue", "extract", "evacuate", "pick up", "pickup", "save survivor", "medevac", "sauve", "secours", "évacue", "evacue")):
        m_surv = re.search(r"surv[\s\-_]?(\d)", low)
        sid = f"SURV-{m_surv.group(1)}" if m_surv else None
        directives.append(CommanderDirective(action="dispatch_rescue", survivor_id=sid))
        notes.append(
            f"Extraction médicale lancée pour {sid or 'tous les survivants découverts'}"
            if lang == "fr"
            else f"Dispatched medic extraction for {sid or 'all discovered survivors'}"
        )

    # 9. Sector scan / send rovers to sector
    if any(k in low for k in ("send", "scan", "explore", "search", "move", "deploy", "go to", "sweep", "envoie", "fouille", "déploie", "deploie", "va au", "vers le")):
        sec = _extract_sector(low)
        if sec and sec != "hazard" and not any(d.action == "add_no_go_zone" for d in directives):
            cnt = _extract_count(low)
            role_f = _extract_role_filter(low)
            directives.append(
                CommanderDirective(
                    action="assign_sector",
                    sector=sec,
                    count=cnt,
                    role_filter=role_f,
                )
            )
            who = f"{cnt} " if cnt else ""
            who += f"{role_f}s" if role_f else ("rovers" if cnt != 1 else "rover")
            notes.append(
                f"{who} envoyé(s) sur le secteur {sec.replace('_', '-')}"
                if lang == "fr"
                else f"Assigned {who} to sweep {sec.replace('_', '-')} sector"
            )

    if not directives:
        help_msg = (
            "Ordre non reconnu. Exemples : 'Envoie 3 robots au nord-est', 'Évite le gaz', "
            "'Rappelle tout le monde sauf les relais', 'Pourquoi R2 s'est arrêté ?', 'Sauve SURV-1', 'Injecte chaos'."
            if lang == "fr"
            else (
                "No direct tactical match found. Try: 'Send 3 rovers to north-east', "
                "'Pull everyone back except relays', 'Avoid the gas hazard', "
                "'Why did R2 stop?', 'Rescue SURV-1', 'Focus R4', or 'Inject chaos'."
            )
        )
        return MissionCommanderPlan(summary=help_msg, radio_callout=None, directives=[])

    joined = "; ".join(notes)
    return MissionCommanderPlan(summary=joined, radio_callout=joined[:110], directives=directives)


def interpret_nl_command(
    command_text: str,
    context_summary: Dict[str, Any],
) -> Dict[str, Any]:
    """Zero-cost Local Ollama first -> optional Gemini (if key set) -> bilingual offline NLP fallback."""
    t0 = time.perf_counter()
    lang = _detect_language(command_text)

    # 1. Local Ollama Edge LLM (100% free, offline, runs on RTX 5060 Ti)
    sys_prompt = (
        "You are SWARM-X Tactical Mission Commander AI controlling a multi-rover search-and-rescue fleet. "
        "Understand English and French orders. Convert the operator's order into structured JSON matching: "
        '{"summary":"concise confirmation in operator language","radio_callout":"short 10-word radio ack",'
        '"directives":[{"action":"assign_sector|recall_to_bay|hold_position|resume_exploration|dispatch_rescue|'
        'set_policy|set_competitive|add_no_go_zone|clear_tactical_marks|fleet_control|focus_robot|explain_rover|inject_chaos",'
        '"sector":null,"count":null,"role_filter":null,"except_relays":false,"survivor_id":null,"policy":null,'
        '"radius_m":null,"command":null,"robot_id":null,"question":null}]}.\n'
        f"Live mission context: {json.dumps(context_summary)}"
    )
    parsed, ms, model = ollama_generate_json(command_text, sys_prompt, timeout=25.0)
    if parsed and isinstance(parsed.get("directives"), list) and parsed["directives"]:
        try:
            plan = MissionCommanderPlan.model_validate(parsed)
            return {
                "source": f"ollama:{model}",
                "language": lang,
                "latency_ms": round(ms, 1),
                "cost_usd": 0.0,
                "summary": plan.summary,
                "radio_callout": plan.radio_callout or plan.summary[:110],
                "directives": [d.model_dump() for d in plan.directives],
            }
        except Exception:
            pass

    # 2. Optional Gemini free tier only if user explicitly configured GEMINI_API_KEY
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if api_key and genai is not None and types is not None:
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=command_text,
                config=types.GenerateContentConfig(
                    system_instruction=sys_prompt,
                    response_mime_type="application/json",
                    response_schema=MissionCommanderPlan,
                    temperature=0.15,
                ),
            )
            if getattr(response, "parsed", None) is not None:
                plan = response.parsed
            else:
                plan = MissionCommanderPlan.model_validate_json(response.text or "{}")
            if plan.directives:
                return {
                    "source": "gemini",
                    "language": lang,
                    "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "cost_usd": 0.0,
                    "summary": plan.summary,
                    "radio_callout": plan.radio_callout or plan.summary[:110],
                    "directives": [d.model_dump() for d in plan.directives],
                }
        except Exception:
            pass

    # 3. Fast bilingual deterministic edge parser ($0.00, <1ms)
    plan = parse_nl_command_offline(command_text)
    return {
        "source": "local_edge_nlp",
        "language": lang,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "cost_usd": 0.0,
        "summary": plan.summary,
        "radio_callout": plan.radio_callout or plan.summary[:110],
        "directives": [d.model_dump() for d in plan.directives],
    }
