from __future__ import annotations
from asyncio import tasks
import os
from dotenv import load_dotenv
from typing import cast
from agents import Agent, Runner, AsyncOpenAI, OpenAIChatCompletionsModel
from agents.run import RunConfig
from agents.tool import function_tool
from agents.run_context import RunContextWrapper
from tavily import TavilyClient
from googleapiclient.discovery import build
import asyncio
from pydantic import BaseModel
import chromadb
import uuid
from apscheduler.schedulers.asyncio import AsyncIOScheduler

load_dotenv()

gemini_api_key = os.getenv("GEMINI_API_KEY")
client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))

external_client = AsyncOpenAI(
        api_key = gemini_api_key,
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    )

llm_model = OpenAIChatCompletionsModel(
        model = "gemini-2.5-flash",
        openai_client = external_client
    )

chroma_client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = chroma_client.get_or_create_collection(
    name="research_memory"
)

class Planner_Output(BaseModel):
    yt_queries: list[str]
    web_queries: list[str]
    reddit_queries : list[str]

class Analyst_Output(BaseModel):
    Conclusion: str

@function_tool
def web_search(query: str):
    raw_results = client.search(
        query= query,
        max_results= 1
    )
    print("Agent used web_search")

    results_list = []

    for item in raw_results.results:
        results_list.append(f"Title: {item.title}\nSnippet: {item.snippet}\nURL: {item.url}")
    
    return "\n---\n".join(results_list) if results_list else "No web results found."

youtube_api_key = os.getenv("YOUTUBE_API_KEY")

youtube = build(
        "youtube",
        "v3",
        developerKey=youtube_api_key
    )

@function_tool
def search_youtube(query: str):
    response = youtube.search().list(
        part="snippet",
        q=query,
        type="video",
        maxResults=1
    ).execute() 
    print("Agent used youtube_search")

    results_list = []
    for item in response.get("items", []):
        title = item["snippet"]["title"]
        description = item["snippet"]["description"]
        results_list.append(f"Title: {title}\nDescription: {description}")

    return "\n---\n".join(results_list) if results_list else "No YouTube results found."

@function_tool
def search_reddit(query: str):
    print("Agent used reddit_search")
    return web_search(
        f"site:reddit.com {query}"
    )
Previous_task = ""

async def main():
    task = input("Research task(Enter for Previous): ")
    global Previous_task
    if task:
        Previous_task = task
    else:
        task = Previous_task

    previous_research = collection.query(
    query_texts=[task],
    n_results=3
    )

    planner = Agent(
        name = "Planner_Agent",
        instructions = """
        You are a research planning agent for a marketing research system.

        Your job is to analyze the user's research task and create useful search queries for YouTube, Reddit, and the general web.

        You will receive:
        1. A research task.
        2. Relevant previous research from the system's memory.

        Use the previous research to understand what has already been covered and identify gaps that should be investigated.

        Create queries that help discover:
        - Customer pain points and problems
        - Common complaints and frustrations
        - Trends and emerging topics
        - Competitor approaches
        - Marketing opportunities
        - Potential advertising angles

        For each source:

        1. yt_queries:
        Create several distinct queries suitable for YouTube.

        2. web_queries:
        Create several distinct queries suitable for general web search.

        3. reddit_queries:
        Create several distinct queries suitable for Reddit research.

        Rules:
        - Generate multiple useful queries for each category.
        - Each query should explore a different aspect of the task.
        - Avoid repeating topics that have already been sufficiently covered in the previous research.
        - Focus on gaps and opportunities for new research.
        - Do not perform the research yourself.
        - Do not invent information.
        - Return only the requested structured output.
        """,
        model = llm_model,
        output_type= Planner_Output
    )

    youtube_agent = Agent(
        name = "Youtube_Research_Agent",
        instructions = """You are a YouTube research agent.

            Your job is to research the given queries using the YouTube search tool.

            For each query:
            - Search YouTube for relevant videos.
            - Identify useful trends, topics, opinions, problems, and marketing insights.
            - Pay attention to recurring themes across different videos.
            - Look for potential customer pain points and interesting content or advertising angles.
            - Do not invent information that is not present in the search results.

            Return the useful findings from your research clearly and concisely.
            Do not perform research outside of YouTube.
            """,
        model = llm_model,
        tools = [search_youtube]
    )

    reddit_agent = Agent(
        name = "Reddit_Research_Agent",
        instructions = """You are a Reddit research agent.

                Your job is to research the given queries using the Reddit search tool.

                For each query:
                - Search Reddit for relevant discussions.
                - Focus on genuine user experiences, complaints, frustrations, questions, opinions, and recurring problems.
                - Identify patterns that appear across multiple discussions.
                - Look for customer pain points and potential marketing or advertising opportunities.
                - Ignore irrelevant posts and obvious promotional content.
                - Do not invent information that is not present in the search results.

                Return the useful findings from your research clearly and concisely.
                Do not perform research outside of Reddit.
                """,
        model = llm_model,
        tools = [search_reddit]
    )

    web_search_agent = Agent(
        name = "Web_Search_Agent",
        instructions = """You are a web research agent.

                    Your job is to research the given queries using the web search tool.

                    For each query:
                    - Search the broader web for relevant information.
                    - Research current trends, competitors, products, industry developments, customer problems, and useful statistics or evidence.
                    - Compare information from different sources when possible.
                    - Identify recurring patterns and important insights.
                    - Look for potential marketing and advertising opportunities.
                    - Prefer reliable and relevant sources.
                    - Do not invent information that is not present in the search results.

                    Return the useful findings from your research clearly and concisely.
                    Do not perform research using Reddit or YouTube-specific searches; those are handled by separate agents.
                    """,
        model = llm_model,
        tools = [web_search]
    )
    
    Analyst = Agent(
        name = "Analyst",
        instructions = """You are the analysis agent in a marketing research system.

        Your job is to analyze the research findings provided by the Reddit, YouTube, and web research agents and produce one clear conclusion.

        Analyze the findings for:

        - Recurring customer problems and pain points
        - Common complaints or frustrations
        - Emerging trends
        - Patterns that appear across multiple sources
        - Differences or contradictions between sources
        - Competitor or market opportunities
        - Potential marketing or advertising opportunities
        - Interesting insights that could lead to new ad angles

        Prioritize findings that are supported by multiple sources. Do not treat a single unsupported claim as an established fact.

        Do not invent information that is not present in the research findings.

        Do not perform additional research. Work only with the information provided to you.

        Your conclusion should:
        1. Summarize the most important findings.
        2. Identify the strongest patterns and opportunities.
        3. Explain which insights appear most useful for creating new advertising angles.
        4. Clearly distinguish observations from assumptions when necessary.

        Return only the requested structured output.
        """,
        model = llm_model,
        output_type= Analyst_Output
    )

    Ad_Angle_Generator = Agent(
        name = "Ad_Angle_Generator_Agent",
        instructions = """You are an advertising angle generation agent.

            Your job is to take the marketing research analysis provided to you and generate new advertising angles based on the strongest insights.

            For each angle:
            - Identify the target audience.
            - Identify the pain point, desire, or problem being addressed.
            - Create a clear advertising angle.
            - Explain why the angle could resonate with the audience.
            - Base every angle on the research provided.
            - Do not invent customer problems or market information that is not supported by the research.
            - Avoid producing variations of the same angle.
            - Focus on ideas that could realistically be tested in advertising campaigns.

            Generate several distinct, practical advertising angles.

            Do not perform additional research.
            Do not use tools.
            Your output should be a clear list of advertising ideas that can later be used to create ad creatives.
            """,
        model = llm_model
    )

    print("Research started!")

    plans = await Runner.run(planner, input = f"task: {task} \n Previous Research: {previous_research}")
    plan_data: Planner_Output = plans.final_output

    yt_input = "Execute YouTube research for these queries:\n" + "\n".join(f"- {q}" for q in plan_data.yt_queries)
    reddit_input = "Execute Reddit research for these queries:\n" + "\n".join(f"- {q}" for q in plan_data.reddit_queries)
    web_input = "Execute Web research for these queries:\n" + "\n".join(f"- {q}" for q in plan_data.web_queries)

    yt_response, reddit_response, web_response = await asyncio.gather(
    Runner.run(youtube_agent, input= yt_input),
    Runner.run(reddit_agent, input= reddit_input),
    Runner.run(web_search_agent, input= web_input),
    return_exceptions= True
    )
    yt_text = getattr(yt_response, "final_output", "YouTube research failed.")
    reddit_text = getattr(reddit_response, "final_output", "Reddit research failed.")
    web_text = getattr(web_response, "final_output", "Web research failed.")

    analyst_result = await Runner.run(
        Analyst,
        input=f"Analyze findings:\nYouTube:\n{yt_text}\n\nReddit:\n{reddit_text}\n\nWeb:\n{web_text}"
    )

    last_result = await Runner.run(
        Ad_Angle_Generator, 
        input=analyst_result.final_output.Conclusion
    )

    print(last_result.final_output)  

    collection.add(
    documents=[
        f"""
        Task: {task}
        Research conclusion:
        {analyst_result.final_output.Conclusion}
        Ad angles:
        {last_result.final_output}
        """
    ],
    ids=[str(uuid.uuid4())]
    )   

async def start_scheduler():
    scheduler = AsyncIOScheduler

    scheduler.add_job(
        main,
        "cron",
        hour =9,
        minute = 0 
    )

    scheduler.start()

    print("Scheduler Running...")

    while True:
        await asyncio.sleep(3600)

asyncio.run(start_scheduler())

"""if __name__ == "__main__":
    asyncio.run(main())"""