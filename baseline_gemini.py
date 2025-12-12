import os
import re
import time
import json
from typing import Optional, Dict, Any
from dotenv import load_dotenv
import pandas as pd
import google.generativeai as genai

# ===================== 1. CONFIG & CLIENT =====================
load_dotenv()
# Set this to a valid Gemini model for your account.
# Common choices (may vary with your API version):
#  - "gemini-1.5-pro"
#  - "gemini-1.5-pro-latest"
#  - "gemini-1.5-flash"
GEMINI_MODEL = "gemini-2.5-pro"

api_key = os.getenv("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("GEMINI_API_KEY environment variable is not set.")

genai.configure(api_key=api_key)

# ===================== 2. CODEBOOK & LABELS =====================

GATEWAY_CODEBOOK = """
TASK
You classify AV-related papers into "gateway domains". For each paper, you see a textual CONTEXT that may include:
- Round 1: title only
- Round 2: title + abstract
- Round 3: title + abstract + a short paper summary

Your job is to assign gateway domains based ONLY on the provided context.

DOMAINS (use these labels EXACTLY in JSON)
- Connection & Connectivity
- Infrastructure & Environment
- Safety & Security
- Governance & Ethics
- Human Factors & Integration
- Data Infrastructure & Simulation
- cannot_classify

RULES
- Domains must reflect the MAIN contribution (problem, method, or evaluation), not just background/future work.
- Assign exactly ONE primary_domain and 0–2 secondary_domains.
- Ignore domains mentioned only briefly in motivation/related work/future work.
- Use meaning/intent first; any keyword lists are soft hints.
- The CONTEXT may be incomplete (e.g. title only). In that case, choose the MOST PLAUSIBLE domain(s) given the context.
- Use cannot_classify only if none of the 6 domains is a reasonable guess based on the text you see.

SHORT DEFINITIONS
- Connection & Connectivity: communication/networking for AVs (V2X/V2V/V2I, VANET, DSRC, C-V2X/5G, IEEE 802.11p; network latency/reliability; RSUs/edge mainly for communication or cooperative perception/planning).
- Infrastructure & Environment: physical/digital road environment (HD/semantic maps, map updates, digital twins of roads; road geometry/surface, unstructured/chaotic roads, local traffic structure; weather/visibility; roadside sensing as infrastructure).
- Safety & Security: making AV systems safe/secure (functional safety, ISO 26262/SOTIF, safety/public safety cases; scenario-based safety testing and coverage; homologation; cyber-risk, attacks, vulnerabilities, anomaly detection, resilience of in-vehicle or V2X systems).
- Governance & Ethics: rules, institutions, or values (AV regulation/policy/legislation; liability/insurance; regulation of cybersecurity/software updates; ethical dilemmas, harm distribution, ethics surveys, personal ethics settings, AI ethics/LLM bias).
- Human Factors & Integration: humans and AVs, and integration into human mobility (user trust, perceived safety, acceptance; transparency/XAI for users/operators; human-in-the-loop, shared control, driver oversight, H-AI teaming; behavior prediction of human road users; integration into everyday travel, fleets, public transport where human behavior/experience is central).
- Data Infrastructure & Simulation: data/simulation infrastructure for AV R&D (AV datasets, perception/decision datasets, GNSS/vehicle data collection, data pipelines, data annotation; simulation tools, virtual testing, closed-/open-loop tests, traffic flow simulation; scenario databases or OpenDRIVE/OpenSCENARIO libraries where the main contribution is the dataset/simulator/benchmark).
- cannot_classify: use only if none of the 6 clearly fits (e.g. purely low-level perception/control/ML with no ecosystem angle, OR the context is too vague to reasonably infer a domain).

TIE-BREAKS
- RSU/CCTV/digital twin/scenario-based testing:
  * comms performance/protocols -> Connection & Connectivity
  * road/environment properties/conditions -> Infrastructure & Environment
  * safety coverage/hazards/certification -> Safety & Security
  * designing dataset/simulator/benchmark -> Data Infrastructure & Simulation
- Surveys/attitudes:
  * moral rules/responsibility/fairness -> Governance & Ethics
  * user trust/comfort/perceived safety/use of AV services -> Human Factors & Integration

OUTPUT JSON FORMAT
Return ONLY JSON (no extra text), with this structure:
{
  "primary_domain": "<one of the 7 labels>",
  "secondary_domains": ["<0–2 other labels>"],
  "justification": "1–3 short sentences explaining your choice."
}

When you fill primary_domain or secondary_domains in JSON, use ONLY the exact labels listed above, without numbers or extra characters.
Do NOT mention the round or the context level in your JSON; just give the classification.
"""

ALLOWED_LABELS = {
    "Connection & Connectivity",
    "Infrastructure & Environment",
    "Safety & Security",
    "Governance & Ethics",
    "Human Factors & Integration",
    "Data Infrastructure & Simulation",
    "cannot_classify",
}


def normalize_domain_label(label: Optional[str]) -> Optional[str]:
    """Normalize messy labels like '7) cannot_classify' -> 'cannot_classify'."""
    if not label:
        return None
    s = str(label).strip()
    # Drop leading numbers like "7) ", "3. ", "2 - "
    s = re.sub(r'^\d+\s*[\)\.\-:]\s*', '', s)

    def canon(x: str) -> str:
        return (
            x.lower()
             .replace(" ", "")
             .replace("_", "")
             .replace("&", "and")
        )

    key = canon(s)
    for allowed in ALLOWED_LABELS:
        if canon(allowed) == key:
            return allowed
    if key == "cannotclassify":
        return "cannot_classify"
    return s


# ===================== 3. DATA LOADING & CONTEXT =====================

def load_dataset(path: str = "nextcleaned_with_summaries.csv") -> pd.DataFrame:
    """
    Load the dataset for baseline classification.

    Expected columns:
      - paper_id or pdf_path (used as ID)
      - Title
      - Abstract Note
      - paper_summary (preferred) or papaer_text (fallback)
      - exp_human_domain (optional human labels)
    """
    df = pd.read_csv(path)

    # stable id
    if "paper_id" in df.columns:
        df["paper_id"] = df["paper_id"].astype(str)
    elif "pdf_path" in df.columns:
        df["paper_id"] = df["pdf_path"].astype(str)
    else:
        df["paper_id"] = df.index.astype(str)

    # title & abstract
    df["title_text"] = df.get("Title", "").fillna("")
    df["abstract_text"] = df.get("Abstract Note", "").fillna("")

    # summary: prefer paper_summary, else papaer_text, else abstract
    if "paper_summary" in df.columns:
        df["summary_text"] = df["paper_summary"].fillna("")
    elif "papaer_text" in df.columns:
        df["summary_text"] = df["papaer_text"].fillna("")
    else:
        df["summary_text"] = df["abstract_text"]

    # human label (optional)
    if "exp_human_domain" in df.columns:
        df["human_label"] = df["exp_human_domain"]
    else:
        df["human_label"] = None

    return df


def build_context(round_id: int, title: str, abstract: str, summary: str) -> str:
    """Build context for R1 / R2 / R3."""
    title = title or ""
    abstract = abstract or ""
    summary = summary or ""
    if round_id == 1:
        return f"Title:\n{title}"
    elif round_id == 2:
        return f"Title:\n{title}\n\nAbstract:\n{abstract}"
    elif round_id == 3:
        return f"Title:\n{title}\n\nAbstract:\n{abstract}\n\nPaper summary:\n{summary}"
    else:
        raise ValueError("round_id must be 1, 2, or 3")


# ===================== 4. GEMINI PROPOSER (BASELINE) =====================

def build_proposer_prompt(context: str) -> str:
    """
    For Gemini, we just build a single string prompt
    including the system-like instructions and the context.
    """
    user_part = f"""
You are the PROPOSER. Classify this AV-related paper into gateway domains.

CONTEXT:
\"\"\"{context.strip()}\"\"\"

Follow the codebook and return ONLY valid JSON with:
- primary_domain
- secondary_domains
- justification
"""
    # Gemini doesn't use explicit system/user roles the same way;
    # we just prepend the codebook and then the user instructions.
    prompt = GATEWAY_CODEBOOK + "\n\n" + user_part
    return prompt


def call_gemini_proposer(context: str, max_retries: int = 3) -> Dict[str, Any]:
    model = genai.GenerativeModel(GEMINI_MODEL)
    prompt = build_proposer_prompt(context)

    for attempt in range(max_retries):
        try:
            resp = model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.2,
                },
            )
            raw = resp.text.strip() if hasattr(resp, "text") else str(resp)

            # Strip ```json fences if present
            if raw.startswith("```"):
                raw = raw.strip().strip("`")
                if raw.lower().startswith("json"):
                    raw = raw[4:].strip()

            result = json.loads(raw)

            primary = normalize_domain_label(result.get("primary_domain"))
            secondary = result.get("secondary_domains", [])
            if not isinstance(secondary, list):
                secondary = []
            secondary = [normalize_domain_label(s) for s in secondary]
            justification = (result.get("justification") or "").strip()

            if primary not in ALLOWED_LABELS:
                raise ValueError(f"Invalid primary_domain: {primary}")

            secondary = [s for s in secondary if s in ALLOWED_LABELS and s != primary]
            secondary = list(dict.fromkeys(secondary))
            if primary == "cannot_classify":
                secondary = []

            return {
                "primary_domain": primary,
                "secondary_domains": secondary,
                "justification": justification,
                "fallback_used": False,
                "raw": raw,
            }

        except Exception as e:
            print(f"[WARN] Gemini proposer attempt {attempt+1} failed: {e}")
            time.sleep(3.0)

    return {
        "primary_domain": "cannot_classify",
        "secondary_domains": [],
        "justification": "Fallback: could not parse Gemini output.",
        "fallback_used": True,
        "raw": "",
    }


# ===================== 5. BASELINE RUNNER (INCREMENTAL) =====================

def run_gemini_baseline(
    input_path: str = "nextcleaned_with_summaries.csv",
    output_path: str = "baseline_gemini.csv",
    start: int = 0,
    end: Optional[int] = None,
):
    """
    Baseline (no debate): Gemini acts as proposer only.
    We run 3 rounds per paper with increasing context.

    Output CSV has one row per (paper_id, round):
      paper_id, round_id, context_type,
      primary_domain, secondary_domains, justification,
      fallback_used, human_label, raw_output
    """
    df = load_dataset(input_path)
    if end is None or end > len(df):
        end = len(df)

    # For resume: check existing results
    if os.path.exists(output_path):
        existing = pd.read_csv(output_path, usecols=["paper_id", "round_id"])
        done_keys = set(
            (str(row["paper_id"]), int(row["round_id"]))
            for _, row in existing.iterrows()
        )
        print(f"[INFO] Found {len(done_keys)} (paper, round) already done.")
    else:
        done_keys = set()
        print("[INFO] No existing Gemini baseline file; starting fresh.")

    for idx in range(start, end):
        row = df.iloc[idx]
        paper_id = str(row["paper_id"])
        title = str(row["title_text"])
        abstract = str(row["abstract_text"])
        summary = str(row["summary_text"])
        human_label = row.get("human_label", None)

        for round_id in (1, 2, 3):
            key = (paper_id, round_id)
            if key in done_keys:
                print(f"[SKIP] paper_id={paper_id}, round={round_id}")
                continue

            ctx = build_context(round_id, title, abstract, summary)
            print(f"[RUN] idx={idx}, paper_id={paper_id}, round={round_id}, model={GEMINI_MODEL}")

            result = call_gemini_proposer(ctx)

            out_row = {
                "paper_id": paper_id,
                "round_id": round_id,
                "context_type": {1: "title", 2: "title+abstract", 3: "title+abstract+summary"}[round_id],
                "primary_domain": result["primary_domain"],
                "secondary_domains": "; ".join(result["secondary_domains"]),
                "justification": result["justification"],
                "fallback_used": result["fallback_used"],
                "human_label": human_label,
                "raw_output": result["raw"],
                "gemini_model": GEMINI_MODEL,
            }

            out_df = pd.DataFrame([out_row])
            file_exists = os.path.exists(output_path)
            out_df.to_csv(
                output_path,
                mode="a",
                index=False,
                header=not file_exists,
            )

            done_keys.add(key)

    print(f"[DONE] Gemini baseline complete. Results in: {output_path}")


# ===================== 6. MAIN =====================

if __name__ == "__main__":
    # You can tweak input_path/output_path or start/end for testing
    run_gemini_baseline(
        input_path="nextcleaned_with_summaries.csv",  # or "nextcleaned.csv" if you haven't added summaries
        output_path="baseline_gemini.csv",
        start=0,
        end=None,  # or a small number like 10 while testing
    )
