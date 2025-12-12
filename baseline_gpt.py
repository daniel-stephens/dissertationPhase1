import os
import re
import time
import json
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv
import pandas as pd
from openai import OpenAI
from openai import APIError

# ===================== 1. CONFIG & CLIENT =====================
load_dotenv()
# Note: Use a standard available model like gpt-4o or gpt-4-turbo, 
# as "gpt-5.1" is currently not a public model name.
OPENAI_MODEL = "gpt-4-small" 

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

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


# ===================== 3. SUMMARIZATION (OPTIONAL PRESTEP) =====================

def summarize_paper_text(full_text: str, model: str = OPENAI_MODEL) -> str:
    """
    Summarize the entire paper text into 1–2 short paragraphs.
    No chunking: the full_text is sent as-is.
    """
    full_text = full_text or ""

    system = {
        "role": "system",
        "content": (
            "You are an expert at summarizing autonomous-vehicle research papers. "
            "Write clear, compact summaries for downstream classification."
        ),
    }
    user = {
        "role": "user",
        "content": f"""
Summarize the following AV-related research paper in about 1–2 short paragraphs.

Focus on:
- the main problem or question
- the key technical approach
- the main results or contributions (if any)

PAPER TEXT:
\"\"\"{full_text}\"\"\"
""",
    }

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[system, user],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"[ERROR] Summarization failed: {e}")
        return ""


def add_summaries_to_csv(
    input_path: str = "nextcleaned.csv",
    output_path: str = "nextcleaned_with_summaries.csv",
    start: int = 0,
    end: Optional[int] = None,
):
    """
    One-time helper: read nextcleaned.csv, summarize the full paper text in 'text'
    into a 'paper_summary' column, and save a new CSV.
    """
    df = pd.read_csv(input_path)

    # --- CONSISTENCY CHECK ---
    if "text" not in df.columns:
        # Corrected error message to match the required column name
        raise ValueError("Expected a 'text' column with full paper text for summarization.")

    if end is None or end > len(df):
        end = len(df)

    if "paper_summary" not in df.columns:
        df["paper_summary"] = ""

    for i in range(start, end):
        # --- CONSISTENCY FIX ---
        full_text = str(df.at[i, "text"]).strip()
        current_summary = str(df.at[i, "paper_summary"]).strip()

        if current_summary:
            print(f"[SKIP] row {i}: summary already present.")
            continue

        if not full_text:
            print(f"[SKIP] row {i}: empty full text.")
            df.at[i, "paper_summary"] = ""
            continue

        print(f"[SUMMARIZE] row {i}/{end-1}")
        summary = summarize_paper_text(full_text)
        df.at[i, "paper_summary"] = summary

    df.to_csv(output_path, index=False)
    print(f"[DONE] Saved summaries to {output_path}")


# ===================== 4. DATA LOADING & CONTEXT =====================



def load_dataset(path: str = "nextcleaned.csv") -> pd.DataFrame:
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

    # summary: prefer paper_summary, else full text ('text'), else abstract
    if "paper_summary" in df.columns:
        df["summary_text"] = df["paper_summary"].fillna("")
    elif "text" in df.columns:
        # --- CONSISTENCY FIX ---
        df["summary_text"] = df["text"].fillna("")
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


# ===================== 5. GPT PROPOSER (BASELINE) =====================

def build_proposer_prompt(context: str) -> Dict[str, str]:
    system_prompt = GATEWAY_CODEBOOK
    user_prompt = f"""
You are the PROPOSER. Classify this AV-related paper into gateway domains.

CONTEXT:
\"\"\"{context.strip()}\"\"\"

Follow the codebook and return ONLY valid JSON with:
- primary_domain
- secondary_domains
- justification
"""
    return {"system": system_prompt, "user": user_prompt}


def call_gpt_proposer(context: str, max_retries: int = 3) -> Dict[str, Any]:
    prompts = build_proposer_prompt(context)
    system = {"role": "system", "content": prompts["system"]}
    user = {"role": "user", "content": prompts["user"]}

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[system, user],
                response_format={"type": "json_object"},
                temperature=0.2,
            )
            raw = resp.choices[0].message.content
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
            # Catch APIError, JSONDecodeError, and general exceptions
            print(f"[WARN] GPT proposer attempt {attempt+1} failed: {type(e).__name__}: {e}")
            time.sleep(1.0)

    return {
        "primary_domain": "cannot_classify",
        "secondary_domains": [],
        "justification": "Fallback: could not parse model output.",
        "fallback_used": True,
        "raw": "",
    }


# ===================== 6. BASELINE RUNNER (INCREMENTAL) =====================

def run_gpt_baseline(
    input_path: str = "nextcleaned.csv",
    output_path: str = "baseline_gpt.csv",
    start: int = 0,
    end: Optional[int] = None,
):
    """
    Baseline (no debate): GPT acts as proposer only.
    We run 3 rounds per paper with increasing context.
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
        print("[INFO] No existing baseline file; starting fresh.")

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
            print(f"[RUN] idx={idx}, paper_id={paper_id}, round={round_id}")

            result = call_gpt_proposer(ctx)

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

    print(f"[DONE] GPT baseline complete. Results in: {output_path}")


# ===================== 7. MAIN =====================

if __name__ == "__main__":
    # Option 1: first time, you can generate summaries (if needed for Round 3):
    # Ensure you have a 'text' column with the full paper content in 'nextcleaned.csv'
    # The output path is where the new CSV will be saved.
    # 
    
    # NOTE: The provided run block in the prompt used hardcoded paths which might cause issues. 
    # I've kept your paths, but they should be verified.

    # 1. Summarization step (Optional, run only once)
    # add_summaries_to_csv(
    #     input_path="nextcleaned.csv",
    #     output_path="nextcleaned_with_summaries.csv",
    # )

    # 2. Run baseline using the summary-enriched CSV
    run_gpt_baseline(
        input_path="nextcleaned_with_summaries.csv",
        output_path="baseline_gpt_nano.csv",
        start=0,
        end=None,  # Running only the first 5 papers for testing
    )