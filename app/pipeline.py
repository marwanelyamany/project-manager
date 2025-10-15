from .agents import (
    GoalDecompositionAgent,
    PriorityAssignmentAgent,
    TimelineGenerationAgent,
    TimeEstimationAgent,
)
from .utils import build_llm

class MultiAgentPlanner:
    def __init__(self, config):
        self.config = config

    def plan_project(self, objective: str, model_choice: str = "groq", max_tasks: int = 8) -> dict:
        llm = build_llm(model_choice, self.config)

        # Initialize the 4 agents
        decomposer = GoalDecompositionAgent(llm)
        estimator = TimeEstimationAgent(llm)
        prioritizer = PriorityAssignmentAgent(llm)
        timelineer = TimelineGenerationAgent(llm)

        # Execute the multi-agent flow
        tasks = decomposer.run(objective=objective, max_tasks=max_tasks)
        
        # --- THE FIX: Hard Enforce the Limit ---
        # If the LLM still outputted extra lines, cut them off here.
        tasks = tasks[:max_tasks] 
        
        # Continue with the exact number of tasks
        tasks = estimator.run(tasks=tasks)
        tasks = prioritizer.run(tasks=tasks)
        timeline_markdown = timelineer.run(tasks=tasks)

        summary = (
            f"Generated {len(tasks)} tasks for the objective. "
            "The plan includes estimates and priority assignments for each work item."
        )
        return {
            "tasks": tasks,
            "timeline_markdown": timeline_markdown,
            "summary": f"Plan generated with {len(tasks)} tasks.",
            "trace": [
                {"agent": "Decomposer", "output": "Created tasks."},
                {"agent": "Estimator", "output": "Added time estimates."},
                {"agent": "Prioritizer", "output": "Set priorities."},
                {"agent": "Timeline", "output": "Generated Markdown Gantt chart."}
            ]
        }