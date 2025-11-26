#!/usr/bin/env python3
"""
LangGraph Slide Generator - Interactive CLI
Generates professional presentations with AI-powered content and images.
"""

import os
import sys
from pathlib import Path
from datetime import datetime

# Load environment variables first
from dotenv import load_dotenv
load_dotenv()

import questionary
from questionary import Style
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
from rich.live import Live
from rich.layout import Layout
from rich.text import Text

from graph import build_graph, create_initial_state
from agents import get_agents

console = Console()

# Custom questionary style
custom_style = Style([
    ('qmark', 'fg:cyan bold'),
    ('question', 'fg:white bold'),
    ('answer', 'fg:cyan'),
    ('pointer', 'fg:cyan bold'),
    ('highlighted', 'fg:cyan bold'),
    ('selected', 'fg:green'),
    ('separator', 'fg:gray'),
    ('instruction', 'fg:gray italic'),
])


def show_banner():
    """Display welcome banner."""
    banner = """
╔═══════════════════════════════════════════════════════════════════════════╗
║                                                                           ║
║   🎨  LangGraph Slide Generator                                          ║
║                                                                           ║
║   Generate professional presentations with AI-powered content             ║
║   and Gemini 3 Pro (Nano Banana 🍌) image generation                      ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝
"""
    console.print(banner, style="cyan")


def check_api_keys():
    """Check if required API keys are set."""
    if not os.environ.get("GEMINI_API_KEY"):
        console.print("\n[red]❌ Missing API key: GEMINI_API_KEY[/red]")
        console.print("[yellow]Please set it in a .env file or as an environment variable.[/yellow]")
        return False
    return True


def get_file_content(file_path: str) -> str:
    """Read content from a file."""
    try:
        with open(file_path, 'r') as f:
            return f.read()
    except Exception as e:
        console.print(f"[red]Error reading file: {e}[/red]")
        return ""


def load_existing_presentation(output_dir: str) -> dict:
    """Load an existing presentation from an output folder."""
    import re
    from pathlib import Path
    
    output_path = Path(output_dir)
    slides_md_path = output_path / "slides.md"
    
    if not slides_md_path.exists():
        console.print(f"[red]No slides.md found in {output_dir}[/red]")
        return None
    
    with open(slides_md_path, 'r') as f:
        content = f.read()
    
    # Parse the markdown to extract slides
    # Split by slide separator (---)
    parts = re.split(r'\n---\n', content)
    
    # First part is frontmatter
    frontmatter = parts[0] if parts else ""
    slide_parts = parts[1:] if len(parts) > 1 else []
    
    slides = []
    for idx, slide_content in enumerate(slide_parts):
        slide_content = slide_content.strip()
        if not slide_content:
            continue
        
        # Check if it's an infographic (bg image) or text slide
        bg_match = re.search(r'!\[bg[^\]]*\]\(\./([^)]+)\)', slide_content)
        title_match = re.search(r'^#\s+(.+)$', slide_content, re.MULTILINE)
        
        if bg_match and not title_match:
            # Infographic slide (image only, no title in md)
            image_filename = bg_match.group(1)
            image_path = str(output_path / image_filename)
            slides.append({
                "index": idx,
                "title": f"Slide {idx}",  # We don't have the title stored
                "content": "",
                "layout": "infographic",
                "image_prompt": None,
                "image_path": image_path if Path(image_path).exists() else None
            })
        elif title_match:
            # Text slide with title
            title = title_match.group(1).strip()
            # Get content after title
            content_after_title = re.sub(r'^#\s+.+\n*', '', slide_content, count=1)
            # Check if there's also a bg image (mixed)
            if bg_match:
                image_filename = bg_match.group(1)
                image_path = str(output_path / image_filename)
                content_after_title = re.sub(r'!\[bg[^\]]*\]\(\./[^)]+\)\n*', '', content_after_title)
                slides.append({
                    "index": idx,
                    "title": title,
                    "content": content_after_title.strip(),
                    "layout": "infographic",
                    "image_prompt": None,
                    "image_path": image_path if Path(image_path).exists() else None
                })
            else:
                slides.append({
                    "index": idx,
                    "title": title,
                    "content": content_after_title.strip(),
                    "layout": "text",
                    "image_prompt": None,
                    "image_path": None
                })
        else:
            # Fallback - treat as text
            slides.append({
                "index": idx,
                "title": f"Slide {idx}",
                "content": slide_content,
                "layout": "text",
                "image_prompt": None,
                "image_path": None
            })
    
    # Try to extract topic from first slide title or frontmatter
    topic = "Untitled Presentation"
    if slides and slides[0]["title"]:
        topic = slides[0]["title"]
    
    # Build state
    state = {
        "input_mode": "existing",
        "input_file_content": None,
        "topic": topic,
        "num_slides": len(slides),
        "audience": "intermediate",
        "image_theme": "professional presentation style",  # Default, user can change
        "author_name": "",
        "company_name": "",
        "logo_path": None,
        "research_results": "",
        "slides": slides,
        "current_slide_idx": 0,
        "output_dir": str(output_path),
        "final_md_path": str(slides_md_path),
        "pdf_path": str(output_path / "slides.pdf"),
        "pptx_path": str(output_path / "slides.pptx"),
        "status": "Loaded from existing"
    }
    
    return state


def list_existing_presentations() -> list:
    """List existing presentations in the output folder."""
    from pathlib import Path
    
    output_base = Path("./output")
    if not output_base.exists():
        return []
    
    presentations = []
    for folder in sorted(output_base.iterdir(), reverse=True):
        if folder.is_dir() and (folder / "slides.md").exists():
            presentations.append(str(folder))
    
    return presentations


def collect_input():
    """Collect all user inputs via interactive prompts."""
    console.print("\n[bold cyan]📋 Configuration[/bold cyan]\n")
    
    # Input mode selection
    input_mode = questionary.select(
        "How would you like to create your presentation?",
        choices=[
            questionary.Choice("From topic (AI researches and generates content)", value="topic"),
            questionary.Choice("From file (provide outline/notes to convert)", value="file"),
        ],
        style=custom_style
    ).ask()
    
    if input_mode is None:
        return None
    
    # Get topic or file
    input_file_content = None
    
    if input_mode == "file":
        file_path = questionary.path(
            "Select your input file:",
            style=custom_style
        ).ask()
        
        if file_path is None:
            return None
            
        input_file_content = get_file_content(file_path)
        if not input_file_content:
            return None
        
        console.print(f"[green]✓ Loaded file: {len(input_file_content)} characters[/green]")
        
        topic = questionary.text(
            "What is the main topic/title for this presentation?",
            style=custom_style
        ).ask()
    else:
        topic = questionary.text(
            "Enter your presentation topic:",
            instruction="(e.g., 'Introduction to Kubernetes Security')",
            style=custom_style
        ).ask()
    
    if topic is None:
        return None
    
    # Audience level (only for topic mode)
    if input_mode == "topic":
        audience = questionary.select(
            "Who is your target audience?",
            choices=[
                questionary.Choice("Beginner - New to the topic", value="beginner"),
                questionary.Choice("Intermediate - Some familiarity", value="intermediate"),
                questionary.Choice("Advanced - Expert-level content", value="advanced"),
            ],
            style=custom_style
        ).ask()
    else:
        audience = questionary.select(
            "Who is your target audience?",
            choices=[
                questionary.Choice("Beginner", value="beginner"),
                questionary.Choice("Intermediate", value="intermediate"),
                questionary.Choice("Advanced", value="advanced"),
            ],
            style=custom_style
        ).ask()
    
    if audience is None:
        return None
    
    # Number of slides
    num_slides = questionary.text(
        "Approximate number of slides?",
        default="10",
        validate=lambda x: x.isdigit() and 3 <= int(x) <= 50,
        instruction="(3-50 slides, AI may adjust by ±2 based on content)",
        style=custom_style
    ).ask()
    
    if num_slides is None:
        return None
    
    # Author and company info
    console.print("\n[bold cyan]👤 Presenter Info[/bold cyan]\n")
    
    author_name = questionary.text(
        "Author/Presenter name:",
        default="",
        instruction="(shown on title slide, leave blank to skip)",
        style=custom_style
    ).ask()
    
    if author_name is None:
        return None
    
    company_name = questionary.text(
        "Company/Organization name:",
        default="",
        instruction="(shown on title slide, leave blank to skip)",
        style=custom_style
    ).ask()
    
    if company_name is None:
        return None
    
    # Logo
    console.print("\n[bold cyan]🖼️  Branding[/bold cyan]\n")
    
    add_logo = questionary.confirm(
        "Add a logo to slides?",
        default=False,
        style=custom_style
    ).ask()
    
    logo_path = None
    if add_logo:
        logo_path = questionary.path(
            "Select logo image file:",
            style=custom_style
        ).ask()
    
    # Image theme
    console.print("\n[dim]Theme examples:[/dim]")
    console.print("[dim]  • minimalist tech illustrations, blue/cyan color palette[/dim]")
    console.print("[dim]  • corporate professional, clean white backgrounds[/dim]")
    console.print("[dim]  • vibrant gradient backgrounds, modern geometric shapes[/dim]")
    console.print("[dim]  • dark mode, neon accents, futuristic style[/dim]\n")
    
    image_theme = questionary.text(
        "Describe the visual theme for your slides:",
        default="minimalist tech illustrations, professional blue color palette",
        style=custom_style
    ).ask()
    
    if image_theme is None:
        return None
    
    # Output directory
    default_output = f"./output/{topic.lower().replace(' ', '_')[:30]}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir = questionary.text(
        "Output directory:",
        default=default_output,
        style=custom_style
    ).ask()
    
    if output_dir is None:
        return None
    
    return {
        "input_mode": input_mode,
        "input_file_content": input_file_content,
        "topic": topic,
        "num_slides": int(num_slides),
        "audience": audience,
        "image_theme": image_theme,
        "output_dir": output_dir,
        "author_name": author_name or "",
        "company_name": company_name or "",
        "logo_path": logo_path,
    }


def show_summary(config: dict):
    """Display configuration summary."""
    table = Table(title="Configuration Summary", show_header=False, border_style="cyan")
    table.add_column("Setting", style="bold")
    table.add_column("Value")
    
    table.add_row("Input Mode", config["input_mode"].title())
    if config.get("input_file_content"):
        table.add_row("Input File", f"{len(config['input_file_content'])} characters loaded")
    table.add_row("Topic", config["topic"])
    table.add_row("Audience", config["audience"].title())
    table.add_row("Slides", f"~{config['num_slides']}")
    table.add_row("Author", config.get("author_name") or "(none)")
    table.add_row("Company", config.get("company_name") or "(none)")
    table.add_row("Logo", config.get("logo_path") or "(none)")
    table.add_row("Theme", config["image_theme"][:50] + "..." if len(config["image_theme"]) > 50 else config["image_theme"])
    table.add_row("Output", config["output_dir"])
    
    console.print()
    console.print(table)
    console.print()


def write_draft_markdown(slides: list, output_dir: str, topic: str) -> str:
    """Write a draft markdown file for preview (no images yet)."""
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    md_content = f"""---
marp: true
theme: default
paginate: true
---

# DRAFT PREVIEW - {topic}

---

"""
    for slide in slides:
        md_content += f"# {slide['title']}\n\n"
        md_content += f"{slide['content']}\n\n"
        md_content += "---\n\n"
    
    draft_path = f"{output_dir}/draft_preview.md"
    with open(draft_path, "w") as f:
        f.write(md_content)
    
    return draft_path


def human_review_slides(slides: list, output_dir: str, topic: str) -> tuple:
    """
    Human-in-the-loop review of slides before image generation.
    Returns (approved, selected_infographic_indices)
    """
    # Write draft for preview
    draft_path = write_draft_markdown(slides, output_dir, topic)
    
    console.print("\n" + "="*60)
    console.print("[bold cyan]📋 SLIDE CONTENT REVIEW[/bold cyan]")
    console.print("="*60 + "\n")
    
    # Show all slides
    for i, slide in enumerate(slides):
        layout_icon = "📝"
        console.print(f"[bold cyan]Slide {i}:[/bold cyan] {slide['title']}")
        # Show first 150 chars of content
        content_preview = slide['content'][:150].replace('\n', ' ')
        if len(slide['content']) > 150:
            content_preview += "..."
        console.print(f"  [dim]{content_preview}[/dim]\n")
    
    console.print(f"\n[dim]Full draft saved to: {draft_path}[/dim]")
    console.print("[dim]You can open this file to review the complete content.[/dim]\n")
    
    # Ask for approval
    approved = questionary.confirm(
        "Approve slide content and proceed with image generation?",
        default=True,
        style=custom_style
    ).ask()
    
    if not approved:
        return False, []
    
    # Ask which slides should be infographics
    console.print("\n[bold cyan]🎨 SELECT INFOGRAPHIC SLIDES[/bold cyan]")
    console.print("[dim]Select slides that would benefit from visual infographics.[/dim]")
    console.print("[dim]Use SPACE to select, ENTER to confirm.[/dim]\n")
    
    # Build choices (exclude title slide)
    choices = []
    for i, slide in enumerate(slides):
        if i == 0:  # Skip title slide
            continue
        choices.append(questionary.Choice(
            title=f"Slide {i}: {slide['title'][:50]}",
            value=i
        ))
    
    selected = questionary.checkbox(
        "Which slides should have infographics?",
        choices=choices,
        style=custom_style
    ).ask()
    
    if selected is None:
        selected = []
    
    console.print(f"\n[green]✓ Selected {len(selected)} slides for infographics[/green]")
    
    return True, selected


def run_workflow(config: dict):
    """Run the LangGraph workflow with human-in-the-loop review."""
    from agents import research_agent, content_agent, visual_decision_agent, image_prompt_agent, image_gen_agent, assemble_markdown, export_agent
    
    # Create initial state
    state = create_initial_state(
        input_mode=config["input_mode"],
        topic=config["topic"],
        num_slides=config["num_slides"],
        audience=config["audience"],
        image_theme=config["image_theme"],
        output_dir=config["output_dir"],
        input_file_content=config.get("input_file_content"),
        author_name=config.get("author_name", ""),
        company_name=config.get("company_name", ""),
        logo_path=config.get("logo_path"),
    )
    
    console.print("\n[bold cyan]🚀 Phase 1: Content Generation[/bold cyan]\n")
    
    # Debug: confirm file content is loaded
    if state.get("input_file_content"):
        console.print(f"  [dim]📄 Input file loaded: {len(state['input_file_content'])} chars[/dim]")
    
    # PHASE 1: Research + Content Generation
    try:
        console.print("  [cyan]🔍 Researching topic...[/cyan]")
        result = research_agent(state)
        state = {**state, **result}
        console.print("  [green]✓ Research complete[/green]")
        
        console.print("  [cyan]📝 Generating slide content...[/cyan]")
        result = content_agent(state)
        state = {**state, **result}
        console.print(f"  [green]✓ Generated {len(state['slides'])} slides[/green]")
        
    except Exception as e:
        console.print(f"\n[red]Error during content generation: {e}[/red]")
        return None
    
    # PHASE 2: Human Review
    approved, selected_infographics = human_review_slides(
        state["slides"], 
        config["output_dir"],
        config["topic"]
    )
    
    if not approved:
        console.print("\n[yellow]Generation cancelled by user.[/yellow]")
        return None
    
    # Run visual decision agent for its recommendations
    console.print("\n[cyan]🎨 Getting AI recommendations for additional infographics...[/cyan]")
    from agents import visual_decision_agent
    result = visual_decision_agent(state)
    state = {**state, **result}
    
    # Merge: Human selections are MANDATORY, plus agent's recommendations
    agent_infographics = set(s["index"] for s in state["slides"] if s["layout"] == "infographic")
    human_infographics = set(selected_infographics)
    final_infographics = agent_infographics.union(human_infographics)
    
    # Apply merged selections
    for slide in state["slides"]:
        if slide["index"] in final_infographics:
            slide["layout"] = "infographic"
        else:
            slide["layout"] = "text"
    
    console.print(f"[green]✓ Final selection: {len(final_infographics)} infographics[/green]")
    console.print(f"  [dim](Your picks: {len(human_infographics)}, AI added: {len(agent_infographics - human_infographics)})[/dim]")
    
    # PHASE 3: Image Generation for all selected slides
    if final_infographics:
        infographic_list = sorted(final_infographics)
        console.print(f"\n[bold cyan]🚀 Phase 2: Generating {len(infographic_list)} Infographics[/bold cyan]\n")
        
        for idx in infographic_list:
            state["current_slide_idx"] = idx
            
            console.print(f"  [cyan]💭 Creating prompt for slide {idx}...[/cyan]")
            result = image_prompt_agent(state)
            state = {**state, **result}
            
            console.print(f"  [cyan]🖼️  Generating image for slide {idx}...[/cyan]")
            result = image_gen_agent(state)
            state = {**state, **result}
            
            if idx < len(state["slides"]) and state["slides"][idx].get("image_path"):
                console.print(f"  [green]✓ Image saved for slide {idx}[/green]")
            else:
                console.print(f"  [yellow]⚠ Image generation failed for slide {idx}[/yellow]")
    
    # PHASE 4: Assemble and Export
    console.print("\n[bold cyan]🚀 Phase 3: Final Assembly[/bold cyan]\n")
    
    console.print("  [cyan]📄 Assembling markdown...[/cyan]")
    result = assemble_markdown(state)
    state = {**state, **result}
    console.print(f"  [green]✓ Markdown saved[/green]")
    
    console.print("  [cyan]📦 Exporting PDF & PPTX...[/cyan]")
    result = export_agent(state)
    state = {**state, **result}
    console.print(f"  [green]✓ Export complete[/green]")
    
    return state


def show_results(state: dict):
    """Display final results."""
    console.print("\n")
    
    # Results panel
    results = Table.grid(padding=(0, 2))
    results.add_column(style="bold cyan")
    results.add_column()
    
    if state.get("final_md_path"):
        results.add_row("📄 Markdown:", state["final_md_path"])
    if state.get("pdf_path") and os.path.exists(state["pdf_path"]):
        results.add_row("📕 PDF:", state["pdf_path"])
    if state.get("pptx_path") and os.path.exists(state["pptx_path"]):
        results.add_row("📊 PowerPoint:", state["pptx_path"])
    
    # Count generated images
    image_count = sum(1 for s in state.get("slides", []) if s.get("image_path"))
    results.add_row("🖼️  Images:", f"{image_count} generated")
    
    panel = Panel(
        results,
        title="[bold green]✅ Generation Complete[/bold green]",
        border_style="green",
    )
    console.print(panel)
    
    # Show slide summary
    console.print("\n[bold cyan]📋 Slide Summary[/bold cyan]\n")
    
    slides_table = Table(show_header=True, header_style="bold")
    slides_table.add_column("#", width=3)
    slides_table.add_column("Title", width=40)
    slides_table.add_column("Layout", width=12)
    slides_table.add_column("Image", width=8)
    
    for slide in state.get("slides", []):
        has_image = "✅" if slide.get("image_path") else "—"
        layout_style = "green" if slide["layout"] == "infographic" else "yellow"
        slides_table.add_row(
            str(slide["index"]),
            slide["title"][:38] + "..." if len(slide["title"]) > 38 else slide["title"],
            f"[{layout_style}]{slide['layout']}[/{layout_style}]",
            has_image
        )
    
    console.print(slides_table)


def review_and_adjust(state: dict, config: dict) -> dict:
    """Interactive review loop to adjust slides before finalizing."""
    from agents import llm_generate, get_client
    from pathlib import Path
    
    while True:
        console.print("\n[bold cyan]📝 Review Your Presentation[/bold cyan]\n")
        
        # Show current slides
        slides_table = Table(show_header=True, header_style="bold")
        slides_table.add_column("#", width=3)
        slides_table.add_column("Title", width=35)
        slides_table.add_column("Layout", width=12)
        slides_table.add_column("Image", width=8)
        slides_table.add_column("Content Preview", width=40)
        
        for slide in state.get("slides", []):
            has_image = "✅" if slide.get("image_path") else "—"
            layout_style = "green" if slide["layout"] == "infographic" else "yellow"
            content_preview = slide["content"][:37] + "..." if len(slide["content"]) > 37 else slide["content"]
            content_preview = content_preview.replace("\n", " ")
            slides_table.add_row(
                str(slide["index"]),
                slide["title"][:33] + "..." if len(slide["title"]) > 33 else slide["title"],
                f"[{layout_style}]{slide['layout']}[/{layout_style}]",
                has_image,
                content_preview
            )
        
        console.print(slides_table)
        
        # Ask what to do
        action = questionary.select(
            "What would you like to do?",
            choices=[
                questionary.Choice("✅ Accept and finish", value="accept"),
                questionary.Choice("🔄 Regenerate a slide's image", value="regen_image"),
                questionary.Choice("✏️  Edit a slide's content", value="edit_content"),
                questionary.Choice("🎨 Change a slide's layout (text ↔ infographic)", value="change_layout"),
                questionary.Choice("👁️  View full slide content", value="view"),
            ],
            style=custom_style
        ).ask()
        
        if action is None or action == "accept":
            break
        
        # Select which slide
        slide_choices = [
            questionary.Choice(f"Slide {s['index']}: {s['title'][:40]}", value=s["index"])
            for s in state["slides"]
        ]
        slide_idx = questionary.select(
            "Which slide?",
            choices=slide_choices,
            style=custom_style
        ).ask()
        
        if slide_idx is None:
            continue
        
        slide = state["slides"][slide_idx]
        
        if action == "view":
            # Show full content
            console.print(f"\n[bold cyan]Slide {slide_idx}: {slide['title']}[/bold cyan]")
            console.print(f"[dim]Layout: {slide['layout']}[/dim]")
            console.print(Panel(slide["content"], title="Content", border_style="cyan"))
            if slide.get("image_prompt"):
                console.print(Panel(slide["image_prompt"], title="Image Prompt", border_style="magenta"))
            questionary.press_any_key_to_continue(style=custom_style).ask()
            
        elif action == "edit_content":
            # Get adjustment instructions
            console.print(f"\n[bold]Current content:[/bold]\n{slide['content']}\n")
            adjustment = questionary.text(
                "What changes do you want? (describe the adjustment)",
                style=custom_style
            ).ask()
            
            if adjustment:
                prompt = f"""Adjust this slide content based on the user's request.

Current title: {slide['title']}
Current content:
{slide['content']}

User's requested change: {adjustment}

Output the revised content only (markdown format, no title). Keep the same general structure but apply the requested changes."""
                
                with console.status("[cyan]Updating content..."):
                    new_content = llm_generate(prompt)
                
                state["slides"][slide_idx]["content"] = new_content.strip()
                console.print("[green]✅ Content updated![/green]")
                
        elif action == "change_layout":
            current = slide["layout"]
            new_layout = "text" if current == "infographic" else "infographic"
            state["slides"][slide_idx]["layout"] = new_layout
            console.print(f"[green]✅ Changed slide {slide_idx} from {current} to {new_layout}[/green]")
            
            # If changing to infographic and no image, offer to generate
            if new_layout == "infographic" and not slide.get("image_path"):
                if questionary.confirm("Generate image for this slide?", default=True, style=custom_style).ask():
                    state = regenerate_slide_image(state, slide_idx, config)
                    
        elif action == "regen_image":
            if slide["layout"] != "infographic":
                console.print("[yellow]This slide is set to 'text' layout. Change to 'infographic' first.[/yellow]")
                continue
            
            # Option to adjust the prompt
            console.print(f"\n[bold]Current image prompt:[/bold]\n{slide.get('image_prompt', 'None')}\n")
            adjust_prompt = questionary.confirm(
                "Do you want to modify the image prompt before regenerating?",
                default=False,
                style=custom_style
            ).ask()
            
            if adjust_prompt:
                adjustment = questionary.text(
                    "Describe how to adjust the image:",
                    style=custom_style
                ).ask()
                
                if adjustment:
                    prompt = f"""Adjust this image generation prompt based on the user's feedback.

Current prompt: {slide.get('image_prompt', '')}

User's feedback: {adjustment}

Output only the revised image generation prompt."""
                    
                    with console.status("[cyan]Updating prompt..."):
                        new_prompt = llm_generate(prompt)
                    state["slides"][slide_idx]["image_prompt"] = new_prompt.strip()
            
            state = regenerate_slide_image(state, slide_idx, config)
    
    # Reassemble markdown and re-export
    console.print("\n[cyan]Reassembling presentation...[/cyan]")
    from agents import assemble_markdown, export_agent
    state = {**state, **assemble_markdown(state)}
    state = {**state, **export_agent(state)}
    
    return state


def regenerate_slide_image(state: dict, slide_idx: int, config: dict) -> dict:
    """Regenerate the image for a specific slide."""
    from google import genai
    from pathlib import Path
    from agents import llm_generate
    
    slide = state["slides"][slide_idx]
    output_dir = state["output_dir"]
    
    # Generate image prompt if needed
    if not slide.get("image_prompt"):
        image_theme = config["image_theme"]
        prompt = f"""Create a detailed image generation prompt for a presentation slide infographic.

Theme/Style: {image_theme}
Slide title: {slide['title']}
Slide content:
{slide['content']}

Create a prompt for an infographic that visualizes this content with the appropriate visual structure.
Output ONLY the image generation prompt."""
        
        with console.status("[cyan]Creating image prompt..."):
            slide["image_prompt"] = llm_generate(prompt).strip()
    
    # Generate the image
    with console.status(f"[cyan]Generating image for slide {slide_idx}..."):
        try:
            client = genai.Client()
            response = client.models.generate_content(
                model="gemini-3-pro-image-preview",
                contents=[slide["image_prompt"]],
            )
            
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            
            for part in response.parts:
                if part.inline_data is not None:
                    image = part.as_image()
                    image_path = f"{output_dir}/slide_{slide_idx}.png"
                    image.save(image_path)
                    state["slides"][slide_idx]["image_path"] = image_path
                    console.print(f"[green]✅ Image generated: {image_path}[/green]")
                    break
        except Exception as e:
            console.print(f"[red]❌ Image generation failed: {e}[/red]")
    
    return state


def main():
    """Main entry point."""
    show_banner()
    
    # Check API keys
    if not check_api_keys():
        sys.exit(1)
    
    # Check for existing presentations
    existing = list_existing_presentations()
    
    # Choose mode: new or edit existing
    mode_choices = [
        questionary.Choice("🆕 Create a new presentation", value="new"),
    ]
    if existing:
        mode_choices.append(questionary.Choice(f"📂 Edit existing presentation ({len(existing)} found)", value="edit"))
    
    mode = questionary.select(
        "What would you like to do?",
        choices=mode_choices,
        style=custom_style
    ).ask()
    
    if mode is None:
        console.print("\n[yellow]Cancelled.[/yellow]")
        sys.exit(0)
    
    if mode == "edit":
        # Select which presentation to edit
        presentation_choices = [
            questionary.Choice(p.split('/')[-1], value=p) for p in existing
        ]
        selected_dir = questionary.select(
            "Select presentation to edit:",
            choices=presentation_choices,
            style=custom_style
        ).ask()
        
        if selected_dir is None:
            console.print("\n[yellow]Cancelled.[/yellow]")
            sys.exit(0)
        
        # Load existing presentation
        console.print(f"\n[cyan]Loading {selected_dir}...[/cyan]")
        final_state = load_existing_presentation(selected_dir)
        
        if final_state is None:
            console.print("[red]Failed to load presentation.[/red]")
            sys.exit(1)
        
        # Ask if they want to set/update the image theme
        console.print(f"\n[dim]Current image theme: {final_state['image_theme']}[/dim]")
        if questionary.confirm("Update the image theme for new images?", default=False, style=custom_style).ask():
            new_theme = questionary.text(
                "Enter new image theme:",
                default=final_state["image_theme"],
                style=custom_style
            ).ask()
            if new_theme:
                final_state["image_theme"] = new_theme
        
        # Create a config for the review loop
        config = {
            "input_mode": "existing",
            "topic": final_state["topic"],
            "num_slides": final_state["num_slides"],
            "audience": final_state["audience"],
            "image_theme": final_state["image_theme"],
            "output_dir": final_state["output_dir"],
        }
        
        # Show what was loaded
        show_results(final_state)
        
        # Go straight to review loop
        final_state = review_and_adjust(final_state, config)
        
        # Show final results
        show_results(final_state)
        
    else:
        # Create new presentation
        config = collect_input()
        if config is None:
            console.print("\n[yellow]Cancelled.[/yellow]")
            sys.exit(0)
        
        # Show summary and confirm
        show_summary(config)
        
        confirm = questionary.confirm(
            "Start generating presentation?",
            default=True,
            style=custom_style
        ).ask()
        
        if not confirm:
            console.print("\n[yellow]Cancelled.[/yellow]")
            sys.exit(0)
        
        # Run the workflow
        final_state = run_workflow(config)
        
        if final_state:
            show_results(final_state)
            
            # Interactive review loop
            final_state = review_and_adjust(final_state, config)
            
            # Show final results
            show_results(final_state)
    
    # Offer to open output directory
    if final_state:
        console.print()
        if questionary.confirm("Open output directory?", default=False, style=custom_style).ask():
            import subprocess
            subprocess.run(["xdg-open", final_state["output_dir"]], check=False)
    
    console.print("\n[dim]Thank you for using LangGraph Slide Generator![/dim]\n")


if __name__ == "__main__":
    main()

