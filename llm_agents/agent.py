"""
AI Agent System - Complete Example
===================================
This demonstrates the difference between:
1. Simple LLM usage (just intelligence)
2. Full AI Agent (intelligence + agency + memory + actions)
"""

import os
import json
from datetime import datetime
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

# Initialize console for beautiful output
console = Console()

# ============================================================================
# PART 1: Simple LLM Usage (No Agency)
# ============================================================================

class SimpleLLM:
    """
    This is just an LLM - it provides intelligence but no agency.
    It can analyze and advise, but cannot take actions or remember context.
    """
    
    def __init__(self, api_key: str, base_url: str = "https://openrouter.ai/api/v1"):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = "nvidia/nemotron-3-nano-30b-a3b:free"
    
    def ask(self, question: str) -> str:
        """Simple question-answer with no memory or actions"""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": question}]
        )
        return response.choices[0].message.content


# ============================================================================
# PART 2: Building an AI Agent (Intelligence + Agency)
# ============================================================================

@dataclass
class Task:
    """Represents a task in our system"""
    id: str
    title: str
    description: str
    priority: str  # high, medium, low
    status: str  # pending, in_progress, completed, blocked
    created_at: str
    due_date: Optional[str] = None
    assigned_to: Optional[str] = None
    dependencies: List[str] = None
    
    def __post_init__(self):
        if self.dependencies is None:
            self.dependencies = []


class AgentMemory:
    """
    Memory system for the agent - stores conversation history and context.
    This is what separates an agent from a simple LLM call.
    """
    
    def __init__(self):
        self.conversation_history: List[Dict] = []
        self.tasks: Dict[str, Task] = {}
        self.user_preferences: Dict = {
            "notification_preference": "email",
            "work_hours": "9am-5pm",
            "timezone": "UTC"
        }
    
    def add_message(self, role: str, content: str):
        """Store conversation for context"""
        self.conversation_history.append({
            "role": role,
            "content": content,
            "timestamp": datetime.now().isoformat()
        })
    
    def get_recent_context(self, num_messages: int = 10) -> List[Dict]:
        """Retrieve recent conversation context"""
        return self.conversation_history[-num_messages:]
    
    def add_task(self, task: Task):
        """Store a task in memory"""
        self.tasks[task.id] = task
    
    def get_task(self, task_id: str) -> Optional[Task]:
        """Retrieve a specific task"""
        return self.tasks.get(task_id)
    
    def get_all_tasks(self) -> List[Task]:
        """Get all tasks"""
        return list(self.tasks.values())
    
    def update_task_status(self, task_id: str, new_status: str):
        """Update a task's status"""
        if task_id in self.tasks:
            self.tasks[task_id].status = new_status


class AgentActions:
    """
    Actions the agent can take - this is what makes it an agent vs just an LLM.
    These are the "muscles" that allow the agent to actually DO things.
    """
    
    def __init__(self, memory: AgentMemory):
        self.memory = memory
    
    def create_task(self, title: str, description: str, priority: str = "medium") -> Task:
        """Action: Create a new task"""
        task = Task(
            id=f"task_{len(self.memory.tasks) + 1}",
            title=title,
            description=description,
            priority=priority,
            status="pending",
            created_at=datetime.now().isoformat()
        )
        self.memory.add_task(task)
        console.print(f"[green]✓ Created task: {task.title}[/green]")
        return task
    
    def update_task(self, task_id: str, **updates) -> bool:
        """Action: Update an existing task"""
        task = self.memory.get_task(task_id)
        if not task:
            console.print(f"[red]✗ Task {task_id} not found[/red]")
            return False
        
        for key, value in updates.items():
            if hasattr(task, key):
                setattr(task, key, value)
        
        console.print(f"[green]✓ Updated task: {task.title}[/green]")
        return True
    
    def send_notification(self, recipient: str, message: str) -> bool:
        """Action: Send a notification (simulated)"""
        console.print(f"[cyan]📧 Sending notification to {recipient}: {message}[/cyan]")
        return True
    
    def check_deadlines(self) -> List[Task]:
        """Action: Check for tasks approaching deadlines"""
        at_risk_tasks = []
        for task in self.memory.get_all_tasks():
            if task.status != "completed" and task.due_date:
                # In a real system, you'd compare dates properly
                at_risk_tasks.append(task)
        
        if at_risk_tasks:
            console.print(f"[yellow]⚠ Found {len(at_risk_tasks)} tasks at risk[/yellow]")
        
        return at_risk_tasks
    
    def analyze_dependencies(self, task_id: str) -> Dict:
        """Action: Check if a task's dependencies are met"""
        task = self.memory.get_task(task_id)
        if not task:
            return {"error": "Task not found"}
        
        blocked = False
        dependency_status = []
        
        for dep_id in task.dependencies:
            dep_task = self.memory.get_task(dep_id)
            if dep_task and dep_task.status != "completed":
                blocked = True
                dependency_status.append({
                    "task": dep_task.title,
                    "status": dep_task.status
                })
        
        return {
            "blocked": blocked,
            "dependencies": dependency_status
        }


class DecisionEngine:
    """
    Decision logic for the agent - this determines what actions to take.
    This is the "reasoning" that transforms intelligence into agency.
    """
    
    def __init__(self, llm_client: OpenAI, memory: AgentMemory, actions: AgentActions):
        self.llm = llm_client
        self.memory = memory
        self.actions = actions
        self.model = "nvidia/nemotron-3-nano-30b-a3b:free"
    
    def decide_next_actions(self, user_input: str) -> Dict:
        """
        Analyze the situation and decide what actions to take.
        This is where the agent demonstrates true agency.
        """
        # Build context from memory
        context = self._build_context()
        
        # Create a structured prompt for decision-making
        decision_prompt = f"""
You are an AI Agent managing tasks and projects. Based on the current context and user input, 
decide what actions to take.

Current Context:
{context}

User Input: {user_input}

Available Actions:
1. create_task(title, description, priority)
2. update_task(task_id, status=new_status)
3. send_notification(recipient, message)
4. check_deadlines()
5. analyze_dependencies(task_id)

Analyze the situation and respond with JSON containing:
{{
    "reasoning": "your analysis of the situation",
    "actions": [
        {{"action": "action_name", "params": {{"param": "value"}}}},
        ...
    ],
    "response_to_user": "what to tell the user"
}}
"""
        
        # Get decision from LLM
        response = self.llm.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": decision_prompt}],
            response_format={"type": "json_object"}
        )
        
        try:
            decision = json.loads(response.choices[0].message.content)
            return decision
        except json.JSONDecodeError:
            return {
                "reasoning": "Unable to parse decision",
                "actions": [],
                "response_to_user": "I need to think about this more carefully."
            }
    
    def _build_context(self) -> str:
        """Build context from memory for decision making"""
        tasks = self.memory.get_all_tasks()
        task_summary = f"Total tasks: {len(tasks)}\n"
        
        for task in tasks:
            task_summary += f"- {task.id}: {task.title} ({task.status}, {task.priority})\n"
        
        recent_messages = self.memory.get_recent_context(5)
        conversation = "\n".join([f"{m['role']}: {m['content']}" for m in recent_messages])
        
        return f"{task_summary}\n\nRecent conversation:\n{conversation}"


class AIAgent:
    """
    Complete AI Agent - combines LLM intelligence with:
    - Goals (task management)
    - Memory (context retention)
    - Decision Logic (reasoning about what to do)
    - Actions (ability to execute)
    """
    
    def __init__(self, api_key: str, base_url: str = "https://openrouter.ai/api/v1"):
        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.memory = AgentMemory()
        self.actions = AgentActions(self.memory)
        self.decision_engine = DecisionEngine(self.client, self.memory, self.actions)
        self.name = "TaskMaster Agent"
    
    def process(self, user_input: str) -> str:
        """
        Main processing loop - this is where agency happens:
        1. Understand the input (LLM intelligence)
        2. Decide what to do (Decision logic)
        3. Take actions (Execute)
        4. Remember everything (Update memory)
        """
        console.print(Panel(f"[bold blue]User:[/bold blue] {user_input}", 
                          title="Input", border_style="blue"))
        
        # Store user input in memory
        self.memory.add_message("user", user_input)
        
        # Make decisions based on context
        decision = self.decision_engine.decide_next_actions(user_input)
        
        console.print(Panel(f"[yellow]{decision.get('reasoning', 'Analyzing...')}[/yellow]", 
                          title="Agent Reasoning", border_style="yellow"))
        
        # Execute decided actions
        action_results = []
        for action_spec in decision.get("actions", []):
            result = self._execute_action(action_spec)
            action_results.append(result)
        
        # Formulate response
        response = decision.get("response_to_user", "Task processed.")
        
        # Store response in memory
        self.memory.add_message("assistant", response)
        
        console.print(Panel(f"[green]{response}[/green]", 
                          title="Agent Response", border_style="green"))
        
        return response
    
    def _execute_action(self, action_spec: Dict) -> str:
        """Execute a specific action"""
        action_name = action_spec.get("action")
        params = action_spec.get("params", {})
        
        console.print(f"[cyan]→ Executing: {action_name}({params})[/cyan]")
        
        if action_name == "create_task":
            task = self.actions.create_task(**params)
            return f"Created task: {task.id}"
        elif action_name == "update_task":
            success = self.actions.update_task(**params)
            return f"Task updated: {success}"
        elif action_name == "send_notification":
            success = self.actions.send_notification(**params)
            return f"Notification sent: {success}"
        elif action_name == "check_deadlines":
            tasks = self.actions.check_deadlines()
            return f"Found {len(tasks)} tasks at risk"
        elif action_name == "analyze_dependencies":
            result = self.actions.analyze_dependencies(**params)
            return f"Dependencies analyzed: {result}"
        else:
            return f"Unknown action: {action_name}"
    
    def show_status(self):
        """Display current agent status"""
        table = Table(title="Agent Status")
        table.add_column("Task ID", style="cyan")
        table.add_column("Title", style="white")
        table.add_column("Status", style="yellow")
        table.add_column("Priority", style="red")
        
        for task in self.memory.get_all_tasks():
            table.add_row(task.id, task.title, task.status, task.priority)
        
        console.print(table)


# ============================================================================
# PART 3: Demonstration - LLM vs Agent
# ============================================================================

def demo_llm_vs_agent(api_key: str):
    """
    Demonstrate the difference between simple LLM usage and a full AI Agent.
    """
    
    console.print("\n" + "="*80)
    console.print("[bold cyan]DEMO 1: Simple LLM (No Agency)[/bold cyan]")
    console.print("="*80 + "\n")
    
    # Simple LLM - just intelligence
    llm = SimpleLLM(api_key)
    
    question = "We have a project deadline tomorrow and the design isn't finished. What should we do?"
    console.print(f"[blue]Question:[/blue] {question}\n")
    
    llm_response = llm.ask(question)
    console.print(f"[green]LLM Response:[/green] {llm_response}\n")
    console.print("[yellow]Note:[/yellow] The LLM gave advice but took NO actions.\n")
    
    console.print("\n" + "="*80)
    console.print("[bold cyan]DEMO 2: AI Agent (Intelligence + Agency)[/bold cyan]")
    console.print("="*80 + "\n")
    
    # AI Agent - intelligence + agency
    agent = AIAgent(api_key)
    
    # Scenario: Setting up a project
    agent.process("Create a high-priority task for website redesign with deadline next week")
    agent.process("Create a task for gathering client feedback, it depends on the design task")
    agent.process("The design task is at risk of missing the deadline. Take appropriate action.")
    
    # Show agent's current state
    console.print("\n")
    agent.show_status()
    
    console.print("\n[bold yellow]Key Differences:[/bold yellow]")
    console.print("• LLM: Provides intelligent advice only")
    console.print("• Agent: Understands → Decides → Acts → Remembers")
    console.print("• Agent maintains context across interactions")
    console.print("• Agent can execute actions in the real world")


# ============================================================================
# PART 4: Main Entry Point
# ============================================================================

if __name__ == "__main__":
    # Load API key from environment
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv("OPENROUTER_API_KEY")
    
    if not api_key:
        console.print("[bold red]Error:[/bold red] OPENROUTER_API_KEY not found in environment")
        console.print("Please create a .env file with: OPENROUTER_API_KEY=your_key_here")
        exit(1)
    
    # Run the demonstration
    demo_llm_vs_agent(api_key)
    
    # Interactive mode
    console.print("\n" + "="*80)
    console.print("[bold cyan]Interactive Mode - Try the Agent Yourself![/bold cyan]")
    console.print("="*80 + "\n")
    
    agent = AIAgent(api_key)
    
    console.print("Type 'status' to see all tasks, 'quit' to exit\n")
    
    while True:
        try:
            user_input = input("You: ").strip()
            
            if user_input.lower() == 'quit':
                console.print("[yellow]Goodbye![/yellow]")
                break
            elif user_input.lower() == 'status':
                agent.show_status()
            elif user_input:
                agent.process(user_input)
            
            print()
            
        except KeyboardInterrupt:
            console.print("\n[yellow]Goodbye![/yellow]")
            break
        except Exception as e:
            console.print(f"[red]Error: {str(e)}[/red]")