from typing import Any, List
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from .utils import normalize_tasks
import re

class BaseAgent:
    def __init__(self, llm: Any, name: str, description: str, prompt_template: PromptTemplate):
        self.llm = llm
        self.name = name
        # LCEL chain for consistent execution
        self.chain = prompt_template | llm | StrOutputParser()

    def execute_chain(self, **kwargs) -> Any:
        """Helper method to run the internal LangChain chain."""
        return self.chain.invoke(kwargs)

class GoalDecompositionAgent(BaseAgent):
    def __init__(self, llm: Any):
        prompt = PromptTemplate(
            input_variables=["objective", "max_tasks"],
            template=(
                "You are a project manager. Break the following objective into EXACTLY {max_tasks} discrete tasks.\n"
                "Objective: '{objective}'\n\n"
                "CRITICAL RULES:\n"
                "1. Output ONLY a numbered list (e.g., 1. Task one).\n"
                "2. Do NOT include introductory phrases, greetings, or conclusions.\n"
                "3. Stop exactly at task {max_tasks}."
            ),
        )
        super().__init__(llm, "task_decomposer", "Breaks goals into tasks", prompt)

    def run(self, objective: str, max_tasks: int) -> List[dict]:
        # Uses the parent's execute_chain method
        raw = self.execute_chain(objective=objective, max_tasks=max_tasks)
        return normalize_tasks(raw)

class TimeEstimationAgent(BaseAgent):
    def __init__(self, llm: Any):
        prompt = PromptTemplate(
            input_variables=["tasks"],
            template=(
                "You are a project estimator. For each task provided, return ONLY a time estimate. "
                "Do not include introductory text or the task description itself.\n"
                "Tasks:\n{tasks}"
            )
        )
        super().__init__(llm, "time_estimator", "Estimates task duration", prompt)

    def run(self, tasks: List[dict]) -> List[dict]:
        task_text = "\n".join([f"{t['id']}. {t['description']}" for t in tasks])
        raw = self.execute_chain(tasks=task_text)
        
        # Clean the output: remove any lines that look like introductions
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        # Filter out lines that don't look like an estimate (simple heuristic)
        clean_estimates = [line for line in lines if not any(word in line.lower() for word in ["here", "sure", "realistic", "list"])]
        
        # Zip carefully: only assign if the lines match
        for task, est in zip(tasks, clean_estimates):
            # Clean "1. 2 hours" -> "2 hours"
            cleaned_est = re.sub(r'^\d+[\.)\s\-]+', '', est)
            task["estimate"] = cleaned_est
        return tasks

class PriorityAssignmentAgent(BaseAgent):
    def __init__(self, llm: Any):
        prompt = PromptTemplate(
            input_variables=["tasks"],
            template=(
                "Assign a priority (High, Medium, or Low) to each task. "
                "Return ONLY the priority levels as a numbered list. No introductions.\n"
                "Tasks:\n{tasks}"
            )
        )
        super().__init__(llm, "priority_assigner", "Assigns task priority", prompt)

    def run(self, tasks: List[dict]) -> List[dict]:
        task_text = "\n".join([f"{t['id']}. {t['description']}" for t in tasks])
        raw = self.execute_chain(tasks=task_text)
        
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        # Filter out conversational filler
        clean_priorities = [line for line in lines if not any(word in line.lower() for word in ["here", "suggested", "urgency", "assignment"])]
        
        for task, prio in zip(tasks, clean_priorities):
            # Clean "1. High" -> "High"
            cleaned_prio = re.sub(r'^\d+[\.)\s\-]+', '', prio)
            task["priority"] = cleaned_prio
        return tasks

class TimelineGenerationAgent(BaseAgent):
    def __init__(self, llm: Any):
        prompt = PromptTemplate(
            input_variables=["tasks"],
            template=(
                "Create a professional Markdown table for these tasks.\n"
                "Include columns for ID, Task Description, Estimate, and Priority.\n"
                "Tasks:\n{tasks}"
            )
        )
        super().__init__(llm, "timeline_gen", "Generates Gantt chart table", prompt)

    def run(self, tasks: List[dict]) -> str:
        task_text = "\n".join([
            f"{t['id']}. {t['description']} (Est: {t.get('estimate', 'TBD')}, Prio: {t.get('priority', 'Medium')})" 
            for t in tasks
        ])
        return self.execute_chain(tasks=task_text)