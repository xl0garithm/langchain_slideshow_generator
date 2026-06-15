"""
LangGraph workflow for slide generation.
Defines state schema and graph structure.
"""

from typing import TypedDict, Optional, Annotated
from langgraph.graph import StateGraph, START, END
import operator


class Slide(TypedDict):
    """Individual slide data structure."""
    index: int
    title: str
    content: str                    # Markdown content for this slide
    layout: str                     # "text" or "infographic"
    image_prompt: Optional[str]     # Generated prompt for image (if infographic)
    image_path: Optional[str]       # Path to generated image (if infographic)


class SlideGenState(TypedDict):
    """State schema for the slide generation workflow."""
    
    # User inputs
    input_mode: str                 # "file" or "topic"
    input_file_content: Optional[str]
    web_research: bool              # Whether to use web search (always on for topic mode)
    topic: str
    num_slides: int
    audience: str                   # "beginner", "intermediate", "advanced"
    image_theme: str                # e.g. "minimalist, blue/cyan palette"
    author_name: str                # Presenter name (for title slide)
    company_name: str               # Company/org name (for title slide)
    logo_path: Optional[str]        # Path to logo image (for all slides)
    
    # Agent outputs
    research_results: str           # From Research Agent
    slides: list[Slide]             # Built up by Content -> VisualDecision -> ImagePrompt -> ImageGen
    current_slide_idx: int          # For iteration through slides
    
    # Final outputs
    output_dir: str                 # e.g. "./output/my_presentation/"
    final_md_path: str              # Path to generated slides.md
    pdf_path: str
    pptx_path: str
    
    # Status tracking
    status: str                     # Current status message for CLI display


def should_generate_image(state: SlideGenState) -> str:
    """
    Conditional edge: decide whether to generate image for current slide.
    Returns "generate" if slide needs image, "skip" otherwise.
    """
    idx = state["current_slide_idx"]
    slides = state["slides"]
    
    if idx >= len(slides):
        return "skip"
    
    slide = slides[idx]
    if slide["layout"] == "infographic" and slide.get("image_prompt"):
        return "generate"
    return "skip"


def more_slides(state: SlideGenState) -> str:
    """
    Conditional edge: check if there are more slides to process.
    Returns "continue" if more slides, "done" otherwise.
    """
    idx = state["current_slide_idx"]
    total = len(state["slides"])
    
    if idx < total:
        return "continue"
    return "done"


def increment_slide_idx(state: SlideGenState) -> dict:
    """Node: increment the current slide index."""
    return {"current_slide_idx": state["current_slide_idx"] + 1}


def build_graph(agents: dict):
    """
    Build the LangGraph workflow for slide generation.
    
    Args:
        agents: Dictionary containing agent functions:
            - research_agent
            - content_agent
            - visual_decision_agent
            - image_prompt_agent
            - image_gen_agent
            - assemble_markdown
            - export_agent
    
    Returns:
        Compiled LangGraph workflow
    """
    graph = StateGraph(SlideGenState)
    
    # Add nodes
    graph.add_node("research", agents["research_agent"])
    graph.add_node("content", agents["content_agent"])
    graph.add_node("visual_decision", agents["visual_decision_agent"])
    graph.add_node("image_prompt", agents["image_prompt_agent"])
    graph.add_node("image_gen", agents["image_gen_agent"])
    graph.add_node("next_slide", increment_slide_idx)
    graph.add_node("assemble", agents["assemble_markdown"])
    graph.add_node("export", agents["export_agent"])
    
    # Linear flow: research -> content -> visual_decision
    graph.add_edge(START, "research")
    graph.add_edge("research", "content")
    graph.add_edge("content", "visual_decision")
    
    # After visual_decision, start slide iteration
    graph.add_edge("visual_decision", "image_prompt")
    
    # Conditional: if current slide needs image, generate it
    graph.add_conditional_edges(
        "image_prompt",
        should_generate_image,
        {"generate": "image_gen", "skip": "next_slide"}
    )
    
    graph.add_edge("image_gen", "next_slide")
    
    # Loop or finish
    graph.add_conditional_edges(
        "next_slide",
        more_slides,
        {"continue": "image_prompt", "done": "assemble"}
    )
    
    graph.add_edge("assemble", "export")
    graph.add_edge("export", END)
    
    return graph.compile()


def create_initial_state(
    input_mode: str,
    topic: str,
    num_slides: int,
    audience: str,
    image_theme: str,
    output_dir: str,
    input_file_content: Optional[str] = None,
    author_name: str = "",
    company_name: str = "",
    logo_path: Optional[str] = None,
    web_research: bool = False
) -> SlideGenState:
    """Create the initial state for the workflow."""
    return SlideGenState(
        input_mode=input_mode,
        input_file_content=input_file_content,
        web_research=web_research,
        topic=topic,
        num_slides=num_slides,
        audience=audience,
        image_theme=image_theme,
        author_name=author_name,
        company_name=company_name,
        logo_path=logo_path,
        research_results="",
        slides=[],
        current_slide_idx=0,
        output_dir=output_dir,
        final_md_path="",
        pdf_path="",
        pptx_path="",
        status="Initializing..."
    )

