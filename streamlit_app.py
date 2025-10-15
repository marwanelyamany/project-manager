import streamlit as st

from app.pipeline import MultiAgentPlanner
from app.config import AppConfig
from app.utils import safe_load_env

safe_load_env()
config = AppConfig()
planner = MultiAgentPlanner(config=config)

st.set_page_config(page_title="AI Project Manager", layout="wide")

st.title("AI-Powered Project Manager")
st.markdown(
    "Build a collaborative multi-agent project planner that breaks goals down, estimates effort, assigns priority, and renders a timeline."
)
# 1. Initialize model_choice outside the if/else block to a safe default string
model_choice: str = "openrouter" 

with st.form(key="project_form"):
    objective = st.text_area("Project Objective", height=140, placeholder="Describe the project goal...")

    available_providers = []
    if config.openrouter_api_key:
        available_providers.append("openrouter")
    if config.groq_api_key:
        available_providers.append("groq")

    if not available_providers:
        st.warning("No supported model provider is available. Set keys in .env.")
        max_tasks = st.slider("Maximum task count", min_value=4, max_value=12, value=8)
        submit = False
    else:
        # 2. Capture the selectbox value
        selected_provider = st.selectbox(
            "Primary LLM Provider",
            available_providers,
            index=0,
        )
        # 3. Explicitly cast to string and provide a final fallback to satisfy the linter
        model_choice = str(selected_provider) if selected_provider else "openrouter"
        
        max_tasks = st.slider("Maximum task count", min_value=4, max_value=12, value=8)
        submit = st.form_submit_button("Generate Plan")

# 4. Final check before calling the planner
if submit and objective.strip():
    with st.spinner("Coordinating agents..."):
        # The linter now knows for a fact that model_choice is a string
        result = planner.plan_project(
            objective=objective,
            model_choice=model_choice, 
            max_tasks=max_tasks,
        )

    st.subheader("1. Goal Breakdown")
    for task in result["tasks"]:
        st.write(f"**{task['id']}. {task['description']}**")
        st.write(f"- Estimated: {task.get('estimate', 'TBD')}")
        st.write(f"- Priority: {task.get('priority', 'Medium')}" )

    st.subheader("2. Summary")
    st.markdown(result["summary"])

    st.subheader("3. Gantt-Style Timeline")
    st.code(result["timeline_markdown"], language="markdown")

    st.subheader("4. Agent Collaboration Trace")
    for step in result["trace"]:
        st.markdown(f"**{step['agent']}**: {step['output']}")

else:
    st.info("Enter a project objective and run the planner.")
