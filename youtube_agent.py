import os
import streamlit as st
from textwrap import dedent
from agno.agent import Agent
from agno.models.groq import Groq
from agno.tools.youtube import YouTubeTools
from dotenv import load_dotenv

# Load API key
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# Initialize agent
youtube_agent = Agent(
    name="YouTube Agent",
    model=Groq(id="qwen/qwen3-32b"),
    tools=[YouTubeTools()],
    show_tool_calls=True,
    instructions=dedent("""
        You are an expert YouTube content analyst! Follow these steps:

        1. Provide an overview: video length, metadata, content type.
        2. Create timestamps for major segments with detailed summaries.
        3. Organize content by themes and progression.

        Style guidelines:
        - Use descriptive titles with emojis (e.g., 📚 Educational, 💻 Technical).
        - Highlight key points, demonstrations, and references.
        - Ensure accuracy and avoid hallucinated timestamps.
    """),
    add_datetime_to_instructions=True,
    markdown=True,
)

# Streamlit UI setup
st.set_page_config(page_title="YouTube Video Summarizer Agent", layout="wide")
st.title("YouTube Video Summarizer with Agno")
st.write("Paste a YouTube video link and watch the summarization live!")

# Input field
youtube_url = st.text_input("Enter YouTube Video URL:", key="youtube_url_input")

# Placeholders for live updates
tool_calls_box = st.expander("🔧 Tool Calls (Live)")
summary_box = st.empty()

# Button for triggering summarization
if st.button("Summarize Video"):
    if not youtube_url.strip():
        st.warning("⚠ Please enter a YouTube video URL.")
    else:
        st.info("⏳ Processing...")
        tool_logs = ""
        final_summary = ""

        with st.spinner("Analyzing video..."):
            for event in youtube_agent.run(f"Summarize this video: {youtube_url}", stream=True):
                # Determine event type by class name (string check)
                name = event.__class__.__name__

                if name.lower().endswith("toolevent"):
                    # Tool call event
                    tool_logs += f"**Tool:** `{event.name}`\n\n**Args:** `{event.arguments}`\n\n"
                    tool_calls_box.markdown(tool_logs)

                elif name.lower().endswith("responsecontentevent"):
                    # AI content response event
                    content = getattr(event, "content", "") or ""
                    final_summary += content
                    summary_box.markdown(final_summary)

        st.success("✅ Summary complete!")


