"""FinTrust analyst console.

A read-and-review console over the FinTrust API. It never issues
refunds, freezes funds, or decides fraud -- it supports a human analyst
who remains the only decision-maker.

Run: scripts/run_demo.sh  (or `streamlit run ui/app.py` with the API
already up and FINTRUST_UI_API_URL / FINTRUST_UI_ANALYST_TOKEN set).
"""

import streamlit as st

from ui.api_client import ApiClient, ApiError

st.set_page_config(page_title="FinTrust Analyst Console", layout="wide")

st.warning("Synthetic data only. Decision support for a human analyst.")
st.title("FinTrust Dispute AI — Analyst Console")


@st.cache_resource
def _client() -> ApiClient:
    return ApiClient.from_env()


try:
    client = _client()
except ApiError as exc:
    st.error(exc.message)
    st.stop()


def api(fn, *args, **kwargs):
    """Call the API and render failures as friendly messages. Returns
    the parsed payload, or None when an error was shown."""
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        st.error(exc.message)
        return None
    except Exception:
        st.error("Something went wrong while talking to the API. "
                 "Check that the API server is running.")
        return None


def _case_options() -> list[str]:
    cases = api(client.list_cases)
    if not cases:
        return []
    return [c["case_id"] for c in cases]


def _pick_case(label: str = "Case") -> str | None:
    options = _case_options()
    if not options:
        st.info("No cases returned by the API.")
        return None
    return st.selectbox(label, options)


def _verdict_badge(verdict: str) -> str:
    return {
        "SUPPORTS": "🟢 SUPPORTS",
        "CONTRADICTS": "🔴 CONTRADICTS",
        "INFORMATIONAL": "⚪ INFORMATIONAL",
        "MISSING": "🟡 MISSING",
        "UNAVAILABLE": "🟠 UNAVAILABLE",
        "NOT_APPLICABLE": "⚫ NOT_APPLICABLE",
    }.get(verdict, verdict)


def _checks_table(checks: list[dict]) -> list[dict]:
    rows = []
    for c in checks:
        ev = c.get("evidence") or {}
        rows.append({
            "check": c["claim_checked"],
            "verdict": _verdict_badge(c["verdict"]),
            "evidence IDs": ", ".join(c.get("source_ids") or []),
            "policy": (c.get("policy") or {}).get("chunk_id", ""),
            "score": ev.get("score", ""),
        })
    return rows


def _result_summary(result: dict) -> None:
    # Full values in code formatting -- st.metric truncates long enums.
    cols = st.columns(3)
    cols[0].markdown(f"**Priority**\n\n`{result['review_priority']}`")
    cols[1].markdown(f"**Recommended route**\n\n`{result['recommended_route']}`")
    cols[2].markdown(f"**Status**\n\n`{result['status']}`")
    if result.get("priority_reasons"):
        st.markdown("**Priority reasons**")
        for r in result["priority_reasons"]:
            st.markdown(f"- {r}")
    ind = result.get("indicators") or {}
    with st.expander("Indicators"):
        st.json(ind)
    if result.get("narrative"):
        st.markdown("**Narrative** — " + result["narrative"])
    for w in result.get("narrative_warnings") or []:
        st.warning(f"Narrative warning: {w}")
    if result.get("unavailable_evidence"):
        st.warning("Some evidence sources were UNAVAILABLE during this "
                   "run; the report marks them and still requires human "
                   "review.")


def _trace_view(trace: list[dict]) -> None:
    st.markdown("**Run trace**")
    st.dataframe(
        [{
            "seq": e["seq"], "kind": e["kind"], "name": e["name"],
            "latency_ms": e.get("latency_ms"),
            "detail": e.get("detail") or {},
        } for e in trace],
        use_container_width=True,
    )
    counts = {"step": 0, "tool_call": 0, "model_call": 0}
    latency = 0.0
    for e in trace:
        counts[e["kind"]] = counts.get(e["kind"], 0) + 1
        latency += e.get("latency_ms") or 0
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Steps", counts.get("step", 0))
    c2.metric("Tool calls", counts.get("tool_call", 0))
    c3.metric("Model calls", counts.get("model_call", 0))
    c4.metric("Total trace latency", f"{latency:.0f} ms")


# ------------------------------------------------------------------ pages

def page_cases() -> None:
    st.header("Cases")
    cases = api(client.list_cases)
    if cases is None:
        return
    if not cases:
        st.info("No cases yet.")
        return
    st.dataframe(
        [{"case_id": c["case_id"], "allegation": c["allegation_type"],
          "status": c["status"], "created_at": c["created_at"]}
         for c in cases],
        use_container_width=True,
    )


def page_case_detail() -> None:
    st.header("Case detail")
    case_id = _pick_case()
    if not case_id:
        return
    case = api(client.get_case, case_id)
    if not case:
        return
    st.subheader(f"{case['case_id']} — {case['status']}")
    st.markdown(f"**Customer** `{case['customer_id']}` · "
                f"**Transaction** `{case['transaction_id']}` · "
                f"**Allegation** `{case['allegation_type']}` · "
                f"**Reported location** {case['customer_reported_location']}")
    st.markdown("**Complaint**")
    st.info(case["complaint_text"])

    st.subheader("Complaint intake")
    intake = api(client.get_intake, case_id)
    if intake is None:
        if st.button("Run intake extraction"):
            intake = api(client.run_intake, case_id)
    if intake:
        st.caption(intake.get("summary_note") or
                   "AI-generated, verify against the complaint")
        st.markdown(f"**Summary (v{intake['version']})** — "
                    f"{intake.get('summary')}")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Extracted facts**")
            st.json(intake.get("facts") or {})
        with col2:
            st.markdown("**Unknown fields**")
            st.json(intake.get("unknown_fields") or [])
            if intake.get("validation_flags"):
                st.warning("Validation flags: "
                           + ", ".join(intake["validation_flags"]))
        if intake.get("differences"):
            with st.expander("Differences flagged (not applied)"):
                st.json(intake["differences"])

    st.subheader("Four-source reconciliation")
    report = api(client.get_reconciliation, case_id)
    if report:
        flag = "YES — transaction location differs from reported" \
            if report["location_mismatch"] else "no"
        st.markdown(f"**Location mismatch:** {flag}")
        st.dataframe(_checks_table(report["checks"]),
                     use_container_width=True)
        st.caption(report.get("note", ""))


def page_investigate() -> None:
    st.header("Investigate")
    case_id = _pick_case()
    if not case_id:
        return
    runtime = st.radio("Runtime", ["langgraph", "adk"], horizontal=True)
    if st.button("Run investigation", type="primary"):
        with st.spinner(f"Running {runtime} investigation — this calls "
                        "the model and may take a minute…"):
            out = api(client.start_investigation, case_id, runtime)
        if out:
            st.session_state["investigation"] = out

    out = st.session_state.get("investigation")
    if not out or out["case_id"] != case_id:
        return
    interrupt = out.get("interrupt") or {}
    paused_at = interrupt.get("paused_at") or interrupt.get("mechanism")
    paused = f" — paused at `{paused_at}`" if paused_at else ""
    st.success(
        f"Run `{out['run_id']}` is **{out['status']}**{paused}. "
        "Only an analyst decision on the Human review page can resume it."
    )
    _result_summary(out["result"])
    run = api(client.get_investigation, out["run_id"])
    if run and run.get("trace"):
        _trace_view(run["trace"])


def page_review() -> None:
    st.header("Human review")
    st.info("Approving or rejecting here only routes the case for "
            "handling. **No refund is issued, no funds are frozen, and "
            "no fraud determination is made.**")
    case_id = _pick_case()
    if not case_id:
        return
    case = api(client.get_case, case_id)
    if not case:
        return
    st.markdown(f"**{case['case_id']}** — status `{case['status']}`")
    if case["status"] != "PENDING_HUMAN_REVIEW":
        st.info("This case is not awaiting review.")
        return
    with st.form("review_form"):
        decision = st.radio("Decision", ["approve", "reject"],
                            horizontal=True)
        rationale = st.text_area(
            "Rationale (required)",
            placeholder="Why this routing decision…")
        submitted = st.form_submit_button("Submit review", type="primary")
    if submitted:
        if not rationale.strip():
            st.error("A rationale is required.")
            return
        out = api(client.review, case_id, decision, rationale.strip())
        if out:
            st.success(
                f"Review recorded: **{out['decision']}** by "
                f"{out['analyst_id']} at {out['reviewed_at']} — case is "
                f"now `{out['status']}`. Any paused investigation resumed "
                "automatically and completed.")


def page_compare() -> None:
    st.header("Compare runtimes")
    st.caption("Runs both runtimes on the same case in comparison mode — "
               "no status change, no human-review gate, no review record.")
    case_id = _pick_case()
    if not case_id:
        return
    if st.button("Run comparison", type="primary"):
        with st.spinner("Running both runtimes — may take a couple of "
                        "minutes with a live model…"):
            out = api(client.compare, case_id)
        if out:
            st.session_state["comparison"] = out

    out = st.session_state.get("comparison")
    if not out or out["case_id"] != case_id:
        return
    lg, adk = out["langgraph"], out["adk"]

    st.subheader("Business results (identical logic expected)")
    rows = [{
        "check": c["claim_checked"],
        "langgraph": _verdict_badge(c["verdict"]),
        "adk": _verdict_badge(
            next(x["verdict"] for x in adk["result"]["checks"]
                 if x["claim_checked"] == c["claim_checked"])),
    } for c in lg["result"]["checks"]]
    st.dataframe(rows, use_container_width=True)

    cols = st.columns(2)
    for col, name, half in (
            (cols[0], "LangGraph", lg), (cols[1], "ADK", adk)):
        with col:
            st.markdown(f"**{name}**")
            st.markdown(f"- priority: `{half['result']['review_priority']}`")
            st.markdown(f"- route: `{half['result']['recommended_route']}`")
            st.markdown(f"- reasons: "
                        + "; ".join(half["result"]["priority_reasons"]))
            st.markdown(f"- narrative warnings: "
                        + (", ".join(half["result"]["narrative_warnings"])
                           or "none"))

    st.subheader("Trace metrics")
    st.dataframe([{
        "runtime": name,
        "steps": half["steps"],
        "tool calls": half["tool_calls"],
        "model calls": half["model_calls"],
        "total latency (ms)": half["total_latency_ms"],
    } for name, half in (("langgraph", lg), ("adk", adk))],
        use_container_width=True)
    with st.expander("Raw traces"):
        for name, half in (("langgraph", lg), ("adk", adk)):
            st.markdown(f"**{name}**")
            _trace_view(half["trace"])


def page_audit() -> None:
    st.header("Audit log")
    case_id = _pick_case()
    if not case_id:
        return
    events = api(client.get_audit, case_id)
    if events is None:
        return
    if not events:
        st.info("No audit events for this case.")
        return
    st.dataframe(
        [{"at": e["event_at"], "actor": f"{e['actor_role']}:{e['actor_id']}",
          "action": e["action"], "detail": e["detail"]} for e in events],
        use_container_width=True,
    )


def page_submit_complaint() -> None:
    st.header("Submit complaint")
    st.caption("Files a dispute complaint as the configured customer. "
               "An analyst investigates it later — nothing is decided "
               "automatically.")
    with st.form("complaint_form"):
        transaction_id = st.text_input(
            "Transaction ID", placeholder="e.g. TXN-98765")
        allegation = st.selectbox(
            "Allegation type",
            ["unauthorized", "duplicate", "suspicious"])
        location = st.text_input(
            "Location you reported", placeholder="e.g. Bengaluru")
        complaint = st.text_area(
            "Complaint", height=140,
            placeholder="Describe what happened…")
        submitted = st.form_submit_button("Submit complaint",
                                          type="primary")
    if submitted:
        missing = [n for n, v in (
            ("transaction ID", transaction_id),
            ("complaint", complaint),
            ("reported location", location),
        ) if not v.strip()]
        if missing:
            st.error("Please fill in: " + ", ".join(missing) + ".")
            return
        out = api(client.create_case, {
            "transaction_id": transaction_id.strip(),
            "complaint_text": complaint.strip(),
            "allegation_type": allegation,
            "customer_reported_location": location.strip(),
        })
        if out:
            st.success(
                f"Complaint filed as **{out['case_id']}** — status "
                f"`{out['status']}`. Track it on the My case status page.")


def page_my_cases() -> None:
    st.header("My case status")
    cases = api(client.list_my_cases)
    if cases is None:
        return
    if not cases:
        st.info("No complaints filed yet — use Submit complaint first.")
        return
    st.dataframe(
        [{"case_id": c["case_id"], "allegation": c["allegation_type"],
          "status": c["status"], "created_at": c["created_at"]}
         for c in cases],
        use_container_width=True,
    )
    case_id = st.selectbox("View a case", [c["case_id"] for c in cases])
    case = api(client.get_my_case, case_id)
    if case:
        st.markdown(f"**{case['case_id']}** — status "
                    f"`{case['status']}`")
        st.markdown("**Complaint**")
        st.info(case["complaint_text"])


ANALYST_PAGES = {
    "Cases": page_cases,
    "Case detail": page_case_detail,
    "Investigate": page_investigate,
    "Human review": page_review,
    "Compare": page_compare,
    "Audit": page_audit,
}

CUSTOMER_PAGES = {
    "Submit complaint": page_submit_complaint,
    "My case status": page_my_cases,
}

st.sidebar.title("FinTrust")
section = st.sidebar.radio("Section", ["Customer", "Analyst"])
if section == "Customer":
    page = st.sidebar.radio("Page", list(CUSTOMER_PAGES))
    CUSTOMER_PAGES[page]()
else:
    st.sidebar.caption("Analyst tools — decision support only.")
    page = st.sidebar.radio("Page", list(ANALYST_PAGES))
    ANALYST_PAGES[page]()
