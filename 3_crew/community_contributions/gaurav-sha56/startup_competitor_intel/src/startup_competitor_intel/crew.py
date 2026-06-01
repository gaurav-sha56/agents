from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai_tools import SerperDevTool


@CrewBase
class StartupCompetitorIntel():
    """StartupCompetitorIntel crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    tool = SerperDevTool(
        country = "INDIA"
    )

    llama = LLM(model="groq/llama-3.3-70b-versatile")
    oss = LLM(model="groq/openai/gpt-oss-120b")
    


    @agent
    def research_analyst(self):
        """Agent to research competitors in the startup space"""
        return Agent(
            config = self.agents_config["research_analyst"],
            llm=self.llama,
            tools=[self.tool],
            verbose=True
        )
    
    @agent
    def market_analyst(self):
        """Agent to analyze market trends and competitor strategies"""
        return Agent(
            config = self.agents_config["market_analyst"],
            llm=self.oss,
            tools=[self.tool],
            verbose=True
        )
    
    @agent
    def report_writer(self):
        """Agent to compile research findings into a comprehensive report"""
        return Agent(
            config = self.agents_config["report_writer"],
            llm=self.oss,
            tools=[],
            verbose=True
        )
    
    @task
    def search_competitors(self):
        return Task(config = self.tasks_config["search_competitors"], verbose=True)
    
    @task
    def analyze_competitive_landscape(self):
        return Task(config = self.tasks_config["analyze_competitive_landscape"], verbose=True)
    
    @task
    def write_intel_report(self):
        return Task(config = self.tasks_config["write_intel_report"], verbose=True, output_file='output/REPORT.md')
    
    @crew
    def crew(self) -> Crew:
        """Define the crew with its agents and tasks"""
        return Crew(
            agents = self.agents,
            tasks = self.tasks,
            process = Process.sequential,
            verbose=True,
            tracing=True
        )