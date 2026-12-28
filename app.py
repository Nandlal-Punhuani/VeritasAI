import asyncio
import streamlit as st
from agents import run_verification

st.set_page_config(
    page_title="VeritasAI | Claim Verification",
    page_icon="🔎",
    layout="wide"
)

st.title("🔎 VeritasAI")
st.subheader("Multi-Agent AI Claim Verification System")
st.write(
    "Submit a factual claim. Specialized AI agents will research it, "
    "evaluate the available evidence, and prepare a report."
)

with st.sidebar:
    st.header("About VeritasAI")
    st.write(
        "VeritasAI is an educational prototype. It assists with research "
        "but does not guarantee that a verdict is correct."
    )
    st.caption("Python • Streamlit • LangChain • LangGraph • MCP • Ollama")

claim = st.text_area(
    "Enter a claim to verify",
    placeholder="Example: The Great Wall of China is visible from the Moon with the naked eye.",
    height=130,
    max_chars=1000
)

verify = st.button("🔍 Verify claim", type="primary", use_container_width=True)

if verify:
    cleaned_claim = claim.strip()

    if len(cleaned_claim) < 10:
        st.warning("Please enter a claim with at least 10 characters.")
    elif len(cleaned_claim) > 1000:
        st.warning("The claim must be 1,000 characters or fewer.")
    else:
        try:
            with st.spinner("The agents are researching and evaluating the claim..."):
                result = asyncio.run(run_verification(cleaned_claim))

            st.success("The verification workflow has finished.")

            st.subheader("Agent findings")
            with st.expander("1. Research Agent", expanded=True):
                st.write(result.get("research", "No research output was returned."))

            with st.expander("2. Verification Agent"):
                st.write(result.get("verification", "No verification output was returned."))

            with st.expander("3. Analysis Agent"):
                st.write(result.get("analysis", "No analysis output was returned."))

            st.divider()
            st.subheader("Final verification report")
            report = result.get("report", "No final report was returned.")
            st.markdown(report)

            st.download_button(
                "⬇️ Download report",
                data=f"Claim: {cleaned_claim}\n\n{report}",
                file_name="veritasai_verification_report.txt",
                mime="text/plain",
                use_container_width=True
            )

        except Exception as exc:
            st.error("The verification could not be completed.")
            st.exception(exc)
            st.info(
                "Check that Ollama is running, the configured model is downloaded, "
                "and the internet connection is available for web search."
            )

st.divider()
st.caption(
    "VeritasAI is an educational decision-support prototype. "
    "Always check important claims against original, authoritative sources."
)
