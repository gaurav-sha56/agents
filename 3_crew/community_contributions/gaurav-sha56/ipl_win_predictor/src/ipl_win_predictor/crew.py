from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai_tools import SerperDevTool
from typing import List
from pydantic import BaseModel, Field
from .tools.push_notification_tool import PushNotificationTool, PushNotificationToolInput


class WinPrediction(BaseModel):
    winner: str = Field(..., description="winner of the match")
    top3_reasons: list[str] = Field(..., description="top 3 reasons for the prediction")
    

@CrewBase
class IplWinPredictor():
    """IplWinPredictor crew"""

    agents: list[BaseAgent]
    tasks: list[Task]

    llm = LLM(
        model="ollama/gemma4:31b-cloud",
        base_url="http://localhost:11434"
    )

    tool = SerperDevTool(
        country="INDIA"
    )

    @agent
    def match_info_searcher(self) -> Agent:
        return Agent(
            config = self.agents_config['match_info_searcher'],
            llm = self.llm,
            tools = [self.tool]
        )
    
    @agent
    def team_analyser(self) -> Agent:
        return Agent(
            config = self.agents_config['team_analyser'],
            llm = self.llm,
            tools = [self.tool]
        )
    

    @agent
    def pitch_analyser(self) -> Agent:
        return Agent(
            config = self.agents_config['pitch_analyser'],
            llm = self.llm,
            tools = [self.tool]
        )
    

    @agent
    def match_info_searcher(self) -> Agent:
        return Agent(
            config = self.agents_config['match_info_searcher'],
            llm = self.llm,
            tools = [self.tool]
        )
    
    @agent
    def win_predictor(self) -> Agent:
        return Agent(
            config = self.agents_config['win_predictor'],
            llm = self.llm,
            output_pydantic = WinPrediction,
            tools = [PushNotificationTool(), self.tool]
        )
    
    @task
    def search_match_info(self) -> Task:
        return Task(
            config=self.tasks_config['search_match_info'],
        )

    @task
    def analyse_teams(self) -> Task:
        return Task(
            config=self.tasks_config['analyse_teams'],
            context=[self.search_match_info()]
        )

    @task
    def analyse_pitch(self) -> Task:
        return Task(
            config=self.tasks_config['analyse_pitch'],
            context=[self.search_match_info()]
        )

    @task
    def predict_winner(self) -> Task:
        return Task(
            config=self.tasks_config['predict_winner'],
            output_pydantic=WinPrediction,
            context=[
                self.search_match_info(),
                self.analyse_teams(),
                self.analyse_pitch()
            ]
        )
    
    @crew
    def crew(self):
        manager = Agent(
            config = self.agents_config['match_manager'],
            allow_delegation = True,
            llm = self.llm
        )

        return Crew(
            agents=self.agents,
            tasks=self.tasks,
            process=Process.hierarchical,
            manager_agent=manager,
            verbose=True,
        )