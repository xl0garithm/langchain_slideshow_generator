"""
Agent definitions for the slide generator workflow.
Contains 6 specialized agents:
1. Research Agent - Gathers info or fact-checks content
2. Content Agent - Generates slide markdown content
3. Visual Decision Agent - Decides layout per slide
4. Image Prompt Agent - Creates image generation prompts
5. Image Generator Agent - Calls Gemini 3 Pro (Nano Banana Pro)
6. Export Agent - Assembles markdown and calls Marp
"""

import os
import re
import sys
import json
import time
import random
import shutil
import subprocess
from typing import Optional
from pathlib import Path

from google import genai
from langchain_community.tools import DuckDuckGoSearchResults
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.table import Table

# Console for agent logging
console = Console()

def agent_log(agent_name: str, action: str, details: str = "", style: str = "dim"):
    """Log agent activity with styled output."""
    console.print(f"  [cyan]┃[/cyan] [bold magenta]{agent_name}[/bold magenta] → [yellow]{action}[/yellow]")
    if details:
        # Wrap long details
        for line in details.split('\n')[:5]:  # Max 5 lines
            if line.strip():
                console.print(f"  [cyan]┃[/cyan]   [{style}]{line[:100]}{'...' if len(line) > 100 else ''}[/{style}]")

# Transient API failures (rate limits, capacity) worth retrying.
RETRYABLE_HINTS = (
    "503", "unavailable", "high demand", "overloaded",
    "429", "resource_exhausted", "rate limit", "quota",
    "500", "internal", "deadline", "timeout",
)


class EmptyImageResponse(Exception):
    """The image model returned a response containing no image.

    This happens intermittently (and on occasional safety filtering); it isn't
    an exception from the API, so we raise our own and treat it as retryable.
    """


def _is_retryable(exc: Exception) -> bool:
    """Heuristically decide whether an API error is worth retrying."""
    if isinstance(exc, EmptyImageResponse):
        return True
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if code in (429, 500, 503):
        return True
    msg = str(exc).lower()
    return any(hint in msg for hint in RETRYABLE_HINTS)


def with_retry(fn, *, max_attempts: int = 5, base_delay: float = 2.0, label: str = "API call"):
    """Call ``fn`` with exponential backoff on transient errors.

    Retries 429/500/503-style failures; re-raises immediately on anything else
    or once attempts are exhausted.
    """
    for attempt in range(1, max_attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - we inspect then re-raise
            if attempt >= max_attempts or not _is_retryable(exc):
                raise
            delay = base_delay * (2 ** (attempt - 1)) + random.uniform(0, 1)
            agent_log(
                "Retry",
                f"{label} failed (attempt {attempt}/{max_attempts}) — retrying in {delay:.1f}s",
                str(exc)[:100],
                style="yellow",
            )
            time.sleep(delay)


# Lazy-load Gemini client
_client = None

def get_client():
    """Get or create the Gemini client."""
    global _client
    if _client is None:
        _client = genai.Client()
    return _client


def llm_generate(prompt: str) -> str:
    """Generate text using Gemini 3.5 Flash (with retry on transient errors)."""
    client = get_client()
    response = with_retry(
        lambda: client.models.generate_content(
            model="gemini-3.5-flash",
            contents=[prompt],
        ),
        label="Gemini 3.5 Flash text",
    )
    return response.text


# =============================================================================
# 1. RESEARCH AGENT
# =============================================================================

def research_agent(state: dict) -> dict:
    """
    Research Agent: Gathers information (topic mode) or fact-checks content (file mode).
    
    Input from state: input_mode, topic, input_file_content
    Output to state: research_results, status
    """
    search = DuckDuckGoSearchResults(num_results=5)
    
    input_mode = state["input_mode"]
    topic = state["topic"]
    
    agent_log("Research Agent", "Starting research", f"Mode: {input_mode}, Topic: {topic}")
    
    if input_mode == "topic":
        # Topic mode: Research the topic
        agent_log("Research Agent", "Tool Call: DuckDuckGo Search", f"Query: '{topic}'")
        search_results = search.invoke(topic)
        agent_log("Research Agent", "Search Results", f"Found {len(search_results)} chars of results")
        
        prompt = f"""You are a research assistant preparing content for a presentation.

Topic: {topic}

Search results:
{search_results}

Based on these search results, provide comprehensive research notes that include:
1. Key concepts and definitions
2. Important facts and statistics
3. Current trends or developments
4. Practical applications or examples
5. Any controversies or different perspectives

Format your response as structured notes that can be used to create presentation slides.
"""
        agent_log("Research Agent", "LLM Call: Synthesizing research notes")
        research_results = llm_generate(prompt)
        agent_log("Research Agent", "Observation", f"Generated {len(research_results)} chars of research notes")
        
    else:
        # File mode: Fact-check the provided content
        content = state.get("input_file_content", "")

        # When the document is the source of truth (e.g. internal/private/fictional
        # material), web verification is pointless or actively harmful — the model
        # may "correct" accurate facts against irrelevant search hits. Default off.
        if not state.get("web_research", False):
            agent_log(
                "Research Agent",
                "Skipping web verification",
                "Using the provided document as the source of truth (no web search)",
            )
            agent_log("Research Agent", "✓ Complete", "Document treated as authoritative")
            return {
                "research_results": "",
                "status": "Research skipped (document is source of truth)",
            }

        agent_log("Research Agent", "Fact-checking mode", f"Content length: {len(content)} chars")

        # Extract key claims to verify
        extract_prompt = f"""Analyze this content and extract the key factual claims that should be verified:

{content}

List each claim that can be fact-checked (statistics, dates, names, technical facts, etc.)
"""
        agent_log("Research Agent", "LLM Call: Extracting claims to verify")
        claims = llm_generate(extract_prompt)
        agent_log("Research Agent", "Extracted claims", claims[:200])
        
        # Search for verification
        agent_log("Research Agent", "Tool Call: DuckDuckGo Search", f"Query: '{topic} facts verification'")
        search_results = search.invoke(f"{topic} facts verification")
        
        verify_prompt = f"""You are a fact-checker verifying content for a presentation.

Original content topic: {topic}

Claims to verify:
{claims}

Search results for verification:
{search_results}

Provide a fact-check report:
1. Verified claims (with sources if found)
2. Claims that couldn't be verified
3. Any inaccuracies found with corrections
4. Additional context or updated information

Also include any relevant research that could enhance the presentation.
"""
        agent_log("Research Agent", "LLM Call: Verifying claims")
        research_results = llm_generate(verify_prompt)
        agent_log("Research Agent", "Observation", f"Fact-check complete: {len(research_results)} chars")
    
    agent_log("Research Agent", "✓ Complete", f"Research notes ready")
    return {
        "research_results": research_results,
        "status": "Research complete"
    }


# =============================================================================
# 2. CONTENT AGENT
# =============================================================================

def content_agent(state: dict) -> dict:
    """
    Content Agent: Generates slide-by-slide markdown content.
    
    Input from state: topic, num_slides, audience, research_results, input_file_content
    Output to state: slides (with title and content), status
    """
    topic = state["topic"]
    num_slides = state["num_slides"]
    audience = state["audience"]
    research_results = state["research_results"]
    input_file_content = state.get("input_file_content", "")
    input_mode = state["input_mode"]
    
    agent_log("Content Agent", "Starting content generation", 
              f"Topic: {topic}, Target slides: ~{num_slides}, Audience: {audience}")
    
    file_context = ""
    if input_mode == "file" and input_file_content:
        file_context = f"\nOriginal content to adapt:\n{input_file_content}\n"
        agent_log("Content Agent", "Using file content", f"{len(input_file_content)} chars of input")
    
    agent_log("Content Agent", "LLM Call: Generating slide content")
    
    prompt = f"""Create a presentation on "{topic}" for {audience} audience. Target around {num_slides} slides, but use as many as needed to cover the content properly.

Research: {research_results if research_results else 'Use your knowledge'}

{f'INPUT DOCUMENT TO CONVERT:{chr(10)}{file_context}' if file_context else ''}

CONTENT RULES:
1. PRESERVE slide titles and key concepts from the input document
2. MAINTAIN the order and structure of topics as provided
3. You MAY summarize, condense, or improve formatting for clarity
4. You MAY rephrase bullet points to be more concise
5. NO CODE SAMPLES unless explicitly in the input
6. Use mermaid for timelines/flowcharts where appropriate

QUALITY RULES - IMPORTANT:
- NO empty slides or slides with just "Section Break" or similar
- Every slide MUST have meaningful content (at least 2-3 bullet points or substantial text)
- If a section break is needed, merge it with the next content slide as a subtitle
- NO slides with just 1 line of meaningless content
- Combine thin slides into more substantial ones
- Demo/Live Demo slides should include what will be demonstrated

Respect the input's structure and concepts, but ensure every slide is useful and substantial.

OUTPUT FORMAT - One JSON object per line:
{{"index":0,"title":"Title Here","content":"Subtitle or tagline"}}
{{"index":1,"title":"Slide Title","content":"- Point one\\n- Point two\\n- Point three"}}
{{"index":2,"title":"Timeline","content":"```mermaid\\ntimeline\\n    2022 : Event A\\n    2023 : Event B\\n```"}}

ESCAPING RULES:
- Use \\n for newlines (not actual line breaks)
- Use \\` for backticks inside content  
- Use \\" for quotes inside content
- Each slide must be valid JSON on ONE line

STRUCTURE:
- Slide 0 = title slide (title + subtitle only)
- Middle slides = main content (bullets, mermaid diagrams)
- Include any demo/section title slides from input
- Last slide = summary/conclusion

Generate slides:"""

    response_text = llm_generate(prompt)
    
    # DEBUG: Print raw response to diagnose parsing issues
    print(f"\n[DEBUG] Content Agent raw response (first 1000 chars):\n{response_text[:1000]}\n")
    print(f"[DEBUG] Response length: {len(response_text)} chars\n")
    
    # Parse JSON response with multiple fallback strategies
    slides_data = None
    
    def try_parse_json(text):
        """Try to parse JSON with various cleanup strategies."""
        text = text.strip()
        
        # Remove OUTER markdown code fences only (first ``` to last ```)
        if text.startswith("```"):
            # Find first newline after opening fence
            first_nl = text.find('\n')
            if first_nl > 0:
                # Find last closing fence
                last_fence = text.rfind("```")
                if last_fence > first_nl:
                    text = text[first_nl+1:last_fence].strip()
        
        # Strategy 1: Try line-by-line parsing (each line is a JSON object)
        lines = text.split('\n')
        slides_from_lines = []
        for line in lines:
            line = line.strip().rstrip(',')
            if line.startswith('{') and '"index"' in line:
                try:
                    obj = json.loads(line)
                    if 'index' in obj and 'title' in obj:
                        slides_from_lines.append(obj)
                except:
                    pass
        if len(slides_from_lines) >= 3:
            print(f"[DEBUG] Parsed {len(slides_from_lines)} slides from line-by-line")
            return slides_from_lines
        
        # Strategy 2: Fix newlines in strings then parse as array
        def fix_newlines_in_strings(json_text):
            result = []
            in_string = False
            escape_next = False
            for char in json_text:
                if escape_next:
                    result.append(char)
                    escape_next = False
                elif char == '\\':
                    result.append(char)
                    escape_next = True
                elif char == '"':
                    result.append(char)
                    in_string = not in_string
                elif char == '\n' and in_string:
                    result.append('\\n')
                elif char == '\r' and in_string:
                    pass  # skip carriage returns
                elif char == '\t' and in_string:
                    result.append('\\t')
                else:
                    result.append(char)
            return ''.join(result)
        
        # Try to find JSON array brackets
        array_start = text.find('[')
        array_end = text.rfind(']')
        if array_start >= 0 and array_end > array_start:
            array_text = text[array_start:array_end+1]
            try:
                fixed = fix_newlines_in_strings(array_text)
                result = json.loads(fixed)
                print(f"[DEBUG] Parsed {len(result)} slides from fixed array")
                return result
            except json.JSONDecodeError as e:
                print(f"[DEBUG] Array parse failed: {e}")
        
        # Strategy 3: Extract individual objects with regex
        # Match objects more liberally - find { ... } containing index
        slides = []
        # Find each object by tracking braces
        i = 0
        while i < len(text):
            if text[i] == '{':
                brace_count = 1
                start = i
                i += 1
                while i < len(text) and brace_count > 0:
                    if text[i] == '{':
                        brace_count += 1
                    elif text[i] == '}':
                        brace_count -= 1
                    i += 1
                obj_str = text[start:i]
                if '"index"' in obj_str and '"title"' in obj_str:
                    try:
                        fixed = fix_newlines_in_strings(obj_str)
                        obj = json.loads(fixed)
                        slides.append(obj)
                    except:
                        # Try extracting just the key fields
                        try:
                            idx_match = re.search(r'"index"\s*:\s*(\d+)', obj_str)
                            title_match = re.search(r'"title"\s*:\s*"([^"]*)"', obj_str)
                            content_match = re.search(r'"content"\s*:\s*"((?:[^"\\]|\\.)*)"', obj_str, re.DOTALL)
                            if idx_match and title_match:
                                slides.append({
                                    "index": int(idx_match.group(1)),
                                    "title": title_match.group(1),
                                    "content": content_match.group(1) if content_match else ""
                                })
                        except:
                            pass
            else:
                i += 1
        
        if slides:
            print(f"[DEBUG] Extracted {len(slides)} slides via brace matching")
            return slides
        
        return None
    
    slides_data = try_parse_json(response_text)
    
    if slides_data is None:
        # Try a different approach: ask for simpler format and parse manually
        print(f"Warning: JSON parse failed, trying alternative generation...")
        
        alt_prompt = f"""Generate {num_slides} slide titles and content for a presentation about "{topic}" for {audience} audience.

For each slide, write:
SLIDE [number]
TITLE: [title]
CONTENT:
[bullet points]

---

Generate all {num_slides} slides now:"""
        
        alt_response = llm_generate(alt_prompt)
        
        # Parse the alternative format
        slides_data = []
        slide_blocks = re.split(r'(?:^|\n)(?:SLIDE\s*\d+|---)\s*\n', alt_response)
        
        for i, block in enumerate(slide_blocks):
            if not block.strip():
                continue
            
            title_match = re.search(r'TITLE:\s*(.+?)(?:\n|$)', block)
            content_match = re.search(r'CONTENT:\s*([\s\S]*?)(?:$)', block)
            
            title = title_match.group(1).strip() if title_match else f"Slide {len(slides_data) + 1}"
            content = content_match.group(1).strip() if content_match else block.strip()
            
            if title or content:
                slides_data.append({
                    "index": len(slides_data),
                    "title": title,
                    "content": content
                })
        
        # If still not enough slides, pad with placeholders
        while len(slides_data) < num_slides:
            slides_data.append({
                "index": len(slides_data),
                "title": f"Slide {len(slides_data) + 1}",
                "content": "Content to be added"
            })
    
    # Convert to Slide format
    slides = []
    for slide_data in slides_data:
        slides.append({
            "index": slide_data.get("index", len(slides)),
            "title": slide_data.get("title", "Untitled"),
            "content": slide_data.get("content", ""),
            "layout": "text",  # Default, will be updated by visual_decision_agent
            "image_prompt": None,
            "image_path": None
        })
    
    # Log slide titles
    agent_log("Content Agent", "✓ Complete", f"Generated {len(slides)} slides")
    for s in slides[:5]:  # Show first 5
        agent_log("Content Agent", f"  Slide {s['index']}", s['title'], style="green")
    if len(slides) > 5:
        agent_log("Content Agent", f"  ... and {len(slides) - 5} more", "")
    
    return {
        "slides": slides,
        "status": f"Generated {len(slides)} slides"
    }


# =============================================================================
# 3. VISUAL DECISION AGENT
# =============================================================================

def visual_decision_agent(state: dict) -> dict:
    """
    Visual Decision Agent: Analyzes each slide and decides layout type.
    
    Input from state: slides (with title/content)
    Output to state: slides (with layout field updated), status
    """
    slides = state["slides"]
    
    agent_log("Visual Decision Agent", "Analyzing slides for layout", f"{len(slides)} slides to analyze")
    
    max_infographics = max(1, int(len(slides) * 0.30))
    agent_log("Visual Decision Agent", "Decision: Infographic cap", f"Max {max_infographics} slides (30% of {len(slides)})")
    
    slides_summary = "\n".join([
        f"Slide {s['index']}: {s['title']}\nContent: {s['content']}"
        for s in slides
    ])
    
    num_slides = len(slides)
    max_infographics = max(1, int(num_slides * 0.30))  # Cap at 30%
    
    prompt = f"""Decide layout for each slide. Limit infographics to {max_infographics} slides (30% max).

{slides_summary}

LAYOUT GUIDELINES:
"text" - DEFAULT for most slides:
  - Slide 0 (title slide) - ALWAYS text
  - Regular bullet point content
  - Code examples
  - Definitions and explanations

"infographic" - ONLY use for high-impact visual content (max {max_infographics} slides):
  - **Mermaid diagrams** → convert to visual
  - Timelines, history, evolution
  - Architecture/system diagrams
  - Comparison slides (vs, pros/cons)
  - Summary/conclusion slide

RULES:
1. Slide 0 = ALWAYS "text"
2. Pick only the {max_infographics} BEST candidates for infographics
3. Prioritize: mermaid content > timelines > architecture > summary

OUTPUT (one JSON per line):
{{"index":0,"layout":"text"}}
{{"index":1,"layout":"infographic"}}

Generate:"""

    response_text = llm_generate(prompt)
    
    # Parse response with fallback
    layout_data = None
    try:
        text = response_text.strip()
        
        # Remove markdown code fences
        if text.startswith("```"):
            first_nl = text.find('\n')
            last_fence = text.rfind("```")
            if first_nl > 0 and last_fence > first_nl:
                text = text[first_nl+1:last_fence].strip()
        
        # Strategy 1: Line-by-line parsing
        layout_data = []
        for line in text.split('\n'):
            line = line.strip().rstrip(',')
            if line.startswith('{') and '"index"' in line:
                try:
                    obj = json.loads(line)
                    if 'index' in obj and 'layout' in obj:
                        layout_data.append(obj)
                except:
                    pass
        
        # Strategy 2: Array parsing
        if not layout_data:
            array_match = re.search(r'\[[\s\S]*?\]', text)
            if array_match:
                layout_data = json.loads(array_match.group())
    except (json.JSONDecodeError, AttributeError):
        pass
    
    if layout_data is None or len(layout_data) < len(slides):
        # Fallback: identify best candidates for infographics, cap at 30%
        max_infographics = max(1, int(len(slides) * 0.30))
        
        # Score each slide for infographic suitability
        candidates = []
        for i, slide in enumerate(slides):
            if i == 0:  # Title slide always text
                continue
            
            content_lower = slide["content"].lower()
            title_lower = slide["title"].lower()
            score = 0
            
            # High priority: mermaid diagrams
            if "mermaid" in content_lower:
                score += 100
            # Timeline/history content
            if any(w in title_lower or w in content_lower for w in ["timeline", "history", "evolution", "roadmap"]):
                score += 50
            # Architecture/system diagrams
            if any(w in title_lower or w in content_lower for w in ["architecture", "system", "component", "diagram"]):
                score += 40
            # Comparison content
            if any(w in title_lower for w in ["vs", "comparison", "versus"]):
                score += 30
            # Summary/conclusion
            if i == len(slides) - 1 or any(w in title_lower for w in ["summary", "conclusion", "takeaway"]):
                score += 20
            
            if score > 0:
                candidates.append((i, score))
        
        # Sort by score and take top candidates up to max
        candidates.sort(key=lambda x: x[1], reverse=True)
        infographic_indices = set(c[0] for c in candidates[:max_infographics])
        
        layout_data = []
        for i, slide in enumerate(slides):
            if i == 0:
                layout_data.append({"index": i, "layout": "text"})
            elif i in infographic_indices:
                layout_data.append({"index": i, "layout": "infographic"})
            else:
                layout_data.append({"index": i, "layout": "text"})
    
    # Update slides with layout decisions
    layout_map = {item["index"]: item["layout"] for item in layout_data}
    for slide in slides:
        slide["layout"] = layout_map.get(slide["index"], "text")
    
    # ENFORCE: Slide 0 (title slide) is ALWAYS text - no exceptions
    if slides and slides[0]["index"] == 0:
        slides[0]["layout"] = "text"
    
    # ENFORCE: Cap infographics at 30%
    max_infographics = max(1, int(len(slides) * 0.30))
    infographic_count = sum(1 for s in slides if s["layout"] == "infographic")
    
    if infographic_count > max_infographics:
        agent_log("Visual Decision Agent", "Enforcing cap", f"Reducing from {infographic_count} to {max_infographics}")
        # Convert excess infographics back to text (keep first N)
        count = 0
        for slide in slides:
            if slide["layout"] == "infographic":
                count += 1
                if count > max_infographics:
                    slide["layout"] = "text"
        infographic_count = max_infographics
    
    # Log decisions
    agent_log("Visual Decision Agent", "✓ Complete", f"{infographic_count} infographics, {len(slides) - infographic_count} text")
    for s in slides:
        layout_icon = "🖼️" if s["layout"] == "infographic" else "📝"
        agent_log("Visual Decision Agent", f"  {layout_icon} Slide {s['index']}", f"{s['title'][:40]}", style="green")
    
    return {
        "slides": slides,
        "current_slide_idx": 0,  # Reset for iteration
        "status": f"Layout decided: {infographic_count} infographics, {len(slides) - infographic_count} text"
    }


# =============================================================================
# 4. IMAGE PROMPT AGENT
# =============================================================================

def _parse_mermaid_items(content: str) -> list:
    """Extract the verbatim labels from a mermaid block, in order.

    Handles `timeline` (``year : a | b``) and node-based diagrams
    (``A[Label]``, ``B(Label)``, ``C{Label}``). Returns a list of strings like
    ``["2011 — Founded in Charlotte, NC; Launched Best Checking", ...]`` so the
    real text can be fed straight to the image model instead of being rewritten.
    """
    m = re.search(r"```mermaid\s*\n(.*?)```", content, flags=re.DOTALL)
    body = m.group(1) if m else content

    diagram_keywords = ("timeline", "flowchart td", "flowchart lr", "graph td",
                        "graph lr", "sequencediagram", "gantt", "pie")
    items = []
    for raw in body.splitlines():
        line = raw.strip()
        if not line or line.lower() in diagram_keywords:
            continue
        if line.lower().startswith(("title ", "section ")):
            continue
        if " : " in line:  # timeline entry: "2011 : Founded ... | Launched ..."
            left, right = line.split(" : ", 1)
            items.append(f"{left.strip()} — {right.replace(' | ', '; ').strip()}")
            continue
        # Node-based diagrams: pull labels inside [], (), {}
        labels = re.findall(r"[\[\(\{]\s*\"?(.*?)\"?\s*[\]\)\}]", line)
        for lab in labels:
            lab = lab.strip()
            if lab:
                items.append(lab)
    return items


def image_prompt_agent(state: dict) -> dict:
    """
    Image Prompt Agent: Generates detailed image prompts for infographic slides.

    Input from state: slides, image_theme, current_slide_idx
    Output to state: slides (with image_prompt updated for current slide), status
    """
    idx = state["current_slide_idx"]
    slides = state["slides"]
    image_theme = state["image_theme"]
    
    if idx >= len(slides):
        return {"status": "No more slides to process"}
    
    slide = slides[idx]
    
    # Skip if not an infographic slide
    if slide["layout"] != "infographic":
        agent_log("Image Prompt Agent", f"Skip Slide {idx}", "Text-only layout", style="dim")
        return {
            "slides": slides,
            "status": f"Slide {idx} is text-only, skipping image"
        }
    
    agent_log("Image Prompt Agent", f"Processing Slide {idx}", slide['title'])
    
    # Check if content has mermaid diagram
    has_mermaid = "mermaid" in slide['content'].lower()
    if has_mermaid:
        agent_log("Image Prompt Agent", "Detected: Mermaid diagram", "Will convert to visual")

    # For diagrams we can parse, build the image prompt DETERMINISTICALLY from the
    # real labels and instruct verbatim rendering. This avoids the lossy LLM
    # rewrite that previously dropped the actual text and let the image model
    # invent generic milestones / placeholder text.
    if has_mermaid:
        items = _parse_mermaid_items(slide['content'])
        if items:
            numbered = "\n".join(f"{i + 1}. {it}" for i, it in enumerate(items))
            agent_log("Image Prompt Agent", "Parsed diagram", f"{len(items)} items (verbatim)")
            image_prompt = f"""A clean, professional 16:9 widescreen presentation infographic.

Title, render exactly: "{slide['title']}"
Visual style: {image_theme}; flat design, bold readable sans-serif text, subtle accents, small relevant flat icon per node, Apple Keynote aesthetic.

Render EXACTLY the following {len(items)} items, in this order, as connected nodes along a clean horizontal timeline/flow. Use this text VERBATIM — do NOT paraphrase, shorten, summarize, reorder, translate, invent, or add any items:

{numbered}

LAYOUT RULES:
- Each item appears EXACTLY ONCE, as a single node/card. Do NOT repeat any year, label, or description anywhere else in the image (no duplicate text above and below a node).
- Within each node, show the leading year/label prominently at the top and the rest of that item's text directly beneath it, grouped together.
- Alternate nodes above/below the connecting line if helpful, but never duplicate a node's text to do so.

CRITICAL: Every word of text appearing in the image must come from the list above and the title. Do NOT add any other words, headings, labels, captions, or any placeholder / "Lorem ipsum" text."""
            slides[idx]["image_prompt"] = image_prompt
            agent_log("Image Prompt Agent", "✓ Prompt built", image_prompt[:100])
            return {
                "slides": slides,
                "status": f"Built verbatim image prompt for slide {idx}"
            }
        # Unparseable mermaid → fall back to the LLM-written prompt below.
        prompt = f"""Create a clean slide graphic for this content.

Title: {slide['title']}
Content: {slide['content']}
Theme: {image_theme}

Create a CLEAN but visually appealing graphic with a horizontal timeline or
connected flow, styled nodes/markers, and the EXACT text labels from the content
(do not invent or use placeholder text).

STYLE GUIDELINES:
- Clean, flat design with subtle accents
- Bold readable text with some typographic flair
- Simple icons or small illustrations for visual interest
- Subtle color variations (not complex gradients)
- 16:9 widescreen, presentation quality

Think: modern flat design, clean but not boring. Apple Keynote style.
Output the image prompt."""
    else:
        prompt = f"""Create a clean infographic slide for this content.

Title: {slide['title']}
Content: {slide['content']}
Theme: {image_theme}

Create a CLEAN presentation slide with personality:
- Title prominently displayed with nice typography
- Bullet points with styled icons (not just circles - use relevant simple icons)
- Clean layout with some visual structure
- Modern flat design aesthetic

STYLE GUIDELINES:
- Flat design with subtle depth (light shadows OK)
- Bold, readable text - some typographic character
- Simple but distinctive icons for each point
- Clean color palette from theme (3-4 colors max)
- Some visual flair but not overwhelming
- NO complex gradients or heavy 3D effects
- NO busy textures or cluttered backgrounds

Think: modern tech company presentation - clean, professional, but with personality.
16:9 widescreen slide format.
Output the image prompt."""

    agent_log("Image Prompt Agent", "LLM Call: Generating image prompt")
    response_text = llm_generate(prompt)
    
    # Update the slide with the image prompt
    slides[idx]["image_prompt"] = response_text.strip()
    
    agent_log("Image Prompt Agent", "✓ Prompt generated", response_text.strip()[:100])
    
    return {
        "slides": slides,
        "status": f"Generated image prompt for slide {idx}"
    }


# =============================================================================
# 5. IMAGE GENERATOR AGENT
# =============================================================================

def image_gen_agent(state: dict) -> dict:
    """
    Image Generator Agent: Calls Gemini 3 Pro (Nano Banana Pro) to generate images.
    
    Input from state: slides, current_slide_idx, output_dir
    Output to state: slides (with image_path updated), status
    """
    from google import genai
    
    idx = state["current_slide_idx"]
    slides = state["slides"]
    
    if idx >= len(slides):
        agent_log("Image Gen Agent", f"Skip Slide {idx}", "Index out of range", style="dim")
        return {
            "slides": slides,
            "status": f"Slide index {idx} out of range (only {len(slides)} slides)"
        }
    
    slide = slides[idx]
    agent_log("Image Gen Agent", f"Processing Slide {idx}", slide.get('title', 'Unknown'))
    output_dir = state["output_dir"]
    
    if not slide.get("image_prompt"):
        agent_log("Image Gen Agent", f"Skip Slide {idx}", "No image prompt", style="dim")
        return {
            "slides": slides,
            "status": f"Slide {idx} has no image prompt"
        }
    
    # Ensure output directory exists
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    try:
        # Initialize Gemini client
        client = genai.Client()
        
        agent_log("Image Gen Agent", "API Call: Gemini 3 Pro Image", "gemini-3-pro-image")
        agent_log("Image Gen Agent", "Prompt", slide["image_prompt"][:80] + "...")

        def _generate_image():
            """Call the model and extract the image, retrying empty responses."""
            response = client.models.generate_content(
                model="gemini-3-pro-image",
                contents=[slide["image_prompt"]],
            )
            for part in response.parts:
                if part.inline_data is not None:
                    return part.as_image()
            # Response had no image (intermittent / filtered) — retry as transient.
            raise EmptyImageResponse(f"no image returned for slide {idx}")

        # Generate image using Gemini 3 Pro Image (Nano Banana Pro)
        image = with_retry(_generate_image, label=f"Gemini 3 Pro image (slide {idx})")

        image_path = f"{output_dir}/slide_{idx}.png"
        image.save(image_path)
        slides[idx]["image_path"] = image_path
        agent_log("Image Gen Agent", "✓ Image saved", f"{image_path}")

        return {
            "slides": slides,
            "status": f"Generated image for slide {idx}"
        }
        
    except Exception as e:
        # If image generation fails, mark it and continue
        agent_log("Image Gen Agent", "✗ Failed", str(e)[:80], style="red")
        slides[idx]["image_path"] = None
        return {
            "slides": slides,
            "status": f"Image generation failed for slide {idx}: {str(e)}"
        }


# =============================================================================
# 6. ASSEMBLE MARKDOWN
# =============================================================================

def _prepare_logo(src: Path, dst: Path):
    """Copy the logo into the deck, knocking out a near-white background.

    Logos are often opaque PNGs on a white background, which show as a white box
    on slides. This makes near-white pixels transparent. If the logo already has
    real transparency, it's copied unchanged.
    """
    try:
        from PIL import Image

        im = Image.open(src).convert("RGBA")
        pixels = list(im.getdata())

        # Already has meaningful transparency? Leave it alone.
        if any(a < 250 for (_, _, _, a) in pixels):
            im.save(dst)
            return

        knocked = [
            (r, g, b, 0) if (r >= 230 and g >= 230 and b >= 230) else (r, g, b, a)
            for (r, g, b, a) in pixels
        ]
        im.putdata(knocked)
        im.save(dst)
    except Exception:
        shutil.copy(src, dst)  # fall back to a plain copy on any error


def _demote_mermaid(content: str) -> str:
    """Convert raw ```mermaid blocks into plain readable text.

    Marp doesn't render mermaid, so a slide without a generated image would
    otherwise show an ugly raw code box. This turns timeline-style entries into
    bullets and strips diagram syntax so the fallback is at least legible.
    """
    skip_keywords = ("timeline", "graph td", "graph lr", "flowchart td", "flowchart lr", "sequencediagram")

    def convert(match):
        lines = []
        for raw in match.group(1).splitlines():
            line = raw.strip()
            if not line or line.lower() in skip_keywords:
                continue
            if line.lower().startswith(("title ", "section ")):
                lines.append(f"**{line.split(' ', 1)[1]}**")
            elif " : " in line:
                left, right = line.split(" : ", 1)
                lines.append(f"- **{left.strip()}** — {right.replace(' | ', '; ').strip()}")
            else:
                lines.append(f"- {line}")
        return "\n".join(lines)

    return re.sub(r"```mermaid\s*\n(.*?)```", convert, content, flags=re.DOTALL)


def assemble_markdown(state: dict) -> dict:
    """
    Assemble the final Marp markdown file from slides.

    Input from state: slides, output_dir, topic, author_name, company_name, logo_path
    Output to state: final_md_path, status
    """
    import shutil
    
    slides = state["slides"]
    output_dir = state["output_dir"]
    topic = state["topic"]
    author_name = state.get("author_name", "")
    company_name = state.get("company_name", "")
    logo_path = state.get("logo_path")
    
    agent_log("Assemble Agent", "Building Marp markdown", f"{len(slides)} slides")
    
    # Ensure output directory exists
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Copy logo to output directory if provided
    logo_filename = None
    if logo_path and Path(logo_path).exists():
        agent_log("Assemble Agent", "Copying logo", logo_path)
        logo_filename = Path(logo_path).name
        _prepare_logo(Path(logo_path), Path(output_dir) / logo_filename)
    
    # Build logo CSS if logo is present (using ::before so ::after stays for page numbers)
    logo_css = ""
    if logo_filename:
        logo_css = f"""
  section::before {{
    content: '';
    position: absolute;
    top: 20px;
    right: 30px;
    width: 80px;
    height: 80px;
    background-image: url('./{logo_filename}');
    background-size: contain;
    background-repeat: no-repeat;
    background-position: center;
    z-index: 10;
  }}"""
    
    # Generate Marp frontmatter with top-left aligned styling
    md_content = f"""---
marp: true
theme: default
paginate: true
size: 16:9
backgroundColor: #1a1a2e
color: #eaeaea
footer: "{topic}"
style: |
  section {{
    font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    font-size: 22px;
    padding: 50px 60px 70px 60px;
    display: flex;
    flex-direction: column;
    justify-content: flex-start;
    align-items: flex-start;
  }}
  section > * {{
    width: 100%;
    text-align: left;
  }}
  h1 {{
    color: #00d4ff;
    font-size: 1.8em;
    margin-bottom: 0.5em;
    margin-top: 0;
  }}
  h2 {{
    color: #7b2cbf;
    font-size: 1.2em;
    margin-bottom: 0.4em;
  }}
  ul, ol {{
    margin-top: 0.3em;
    padding-left: 1.5em;
  }}
  li {{
    margin-bottom: 0.4em;
  }}
  a {{
    color: #00d4ff;
  }}
  code {{
    background-color: #16213e;
    color: #00d4ff;
  }}
  strong {{
    color: #ff6b6b;
  }}
  p {{
    margin: 0.3em 0;
  }}
  /* Footer (title) styling - bottom left */
  footer {{
    color: rgba(234, 234, 234, 0.6);
    font-size: 0.7em;
    position: absolute;
    bottom: 20px;
    left: 60px;
  }}
  /* Page number styling - bottom right (Marp uses ::after for pagination) */
  section::after {{
    color: rgba(234, 234, 234, 0.6) !important;
    font-size: 0.8em !important;
    bottom: 20px !important;
    right: 60px !important;
  }}{logo_css}
  /* Title slide specific styling */
  section.title {{
    justify-content: center;
    align-items: center;
    text-align: center;
  }}
  section.title > * {{
    text-align: center;
  }}
  section.title h1 {{
    font-size: 2.5em;
    margin-bottom: 0.3em;
  }}
  .author-info {{
    margin-top: 2em;
    font-size: 1.1em;
    color: #b8b8b8;
  }}
---

"""
    
    # Add each slide
    for i, slide in enumerate(slides):
        if slide["layout"] == "infographic" and slide.get("image_path"):
            # Infographic slide - use image as full background, NO title overlay
            image_filename = Path(slide["image_path"]).name
            md_content += f"![bg contain](./{image_filename})\n\n"
        elif i == 0:
            # Title slide - special formatting with author/company
            md_content += "<!-- _class: title -->\n\n"
            md_content += f"# {slide['title']}\n\n"
            if slide['content']:
                md_content += f"## {slide['content']}\n\n"
            
            # Add author and company info
            author_company_parts = []
            if author_name:
                author_company_parts.append(author_name)
            if company_name:
                author_company_parts.append(company_name)
            if author_company_parts:
                md_content += f"<div class='author-info'>{' | '.join(author_company_parts)}</div>\n\n"
        else:
            # Regular text slide - use markdown content (mermaid demoted to text,
            # since Marp can't render it and there's no generated image here).
            md_content += f"# {slide['title']}\n\n"
            md_content += f"{_demote_mermaid(slide['content'])}\n\n"
        
        md_content += "---\n\n"
    
    # Remove the last slide separator
    md_content = md_content.rstrip("---\n\n")
    
    # Write to file
    final_md_path = f"{output_dir}/slides.md"
    with open(final_md_path, "w") as f:
        f.write(md_content)
    
    agent_log("Assemble Agent", "✓ Complete", f"Wrote {len(md_content)} chars to {final_md_path}")
    
    # Summary of slide types
    infographic_count = sum(1 for s in slides if s["layout"] == "infographic" and s.get("image_path"))
    text_count = len(slides) - infographic_count
    agent_log("Assemble Agent", "Summary", f"{infographic_count} infographic slides, {text_count} text slides")
    
    return {
        "final_md_path": final_md_path,
        "status": f"Assembled markdown at {final_md_path}"
    }


# =============================================================================
# 7. EXPORT AGENT
# =============================================================================

def _resolve_marp() -> Optional[list]:
    """Locate the Marp CLI. Prefers a locally installed binary, then npx.

    Returns the base command list (e.g. ``["/path/marp.cmd"]`` or
    ``["npx", "marp"]``), or ``None`` if Marp can't be found.
    """
    local_bin = Path("node_modules") / ".bin"
    candidates = ["marp.cmd", "marp"] if os.name == "nt" else ["marp"]
    for name in candidates:
        cand = local_bin / name
        if cand.exists():
            return [str(cand.resolve())]

    npx = shutil.which("npx")  # on Windows this is npx.cmd
    if npx:
        return [npx, "marp"]
    return None


def _find_browser() -> Optional[str]:
    """Locate an installed Chrome/Edge for Marp's PDF/PPTX rendering.

    Marp uses puppeteer-core, which does NOT bundle a browser — without one it
    may hang trying to download Chromium. Passing CHROME_PATH avoids that.
    """
    env = os.environ.get("CHROME_PATH")
    if env and Path(env).exists():
        return env

    candidates = []
    if os.name == "nt":
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        pfx86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        local = os.environ.get("LOCALAPPDATA", "")
        candidates = [
            rf"{pf}\Google\Chrome\Application\chrome.exe",
            rf"{pfx86}\Google\Chrome\Application\chrome.exe",
            rf"{local}\Google\Chrome\Application\chrome.exe",
            rf"{pf}\Microsoft\Edge\Application\msedge.exe",
            rf"{pfx86}\Microsoft\Edge\Application\msedge.exe",
        ]
    elif sys.platform == "darwin":
        candidates = [
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        ]
    else:
        for name in ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser", "microsoft-edge"):
            found = shutil.which(name)
            if found:
                return found

    for cand in candidates:
        if cand and Path(cand).exists():
            return cand
    return None


def _run_marp(base: list, args: list, env: dict = None, timeout: int = 180) -> subprocess.CompletedProcess:
    """Run a Marp command, routing .cmd/.bat through cmd.exe on Windows.

    Windows CreateProcess can't execute batch wrappers (npx.cmd, marp.cmd)
    directly, which is why a bare ``["npx", ...]`` call fails with WinError 2.

    ``--no-stdin`` + ``stdin=DEVNULL`` are essential: when Marp's stdin is not a
    TTY (e.g. output is captured), it otherwise blocks forever waiting for a
    Markdown document to be piped in. A timeout is a final safety net.
    """
    cmd = base + args + ["--no-stdin"]
    if os.name == "nt":
        cmd = ["cmd", "/c"] + cmd
    return subprocess.run(
        cmd, capture_output=True, text=True, env=env, timeout=timeout,
        stdin=subprocess.DEVNULL,
    )


def export_agent(state: dict) -> dict:
    """
    Export Agent: Calls Marp CLI to generate PDF and PPTX.

    Input from state: final_md_path, output_dir
    Output to state: pdf_path, pptx_path, status
    """
    output_dir = Path(state["output_dir"]).resolve()
    md_file = output_dir / "slides.md"
    pdf_path = output_dir / "slides.pdf"
    pptx_path = output_dir / "slides.pptx"

    agent_log("Export Agent", "Starting export", str(output_dir))

    errors = []

    marp_base = _resolve_marp()
    if marp_base is None:
        msg = "Marp CLI not found. Run 'npm install' in the project directory."
        agent_log("Export Agent", "✗ Marp unavailable", msg, style="red")
        return {
            "pdf_path": "",
            "pptx_path": "",
            "status": f"Export skipped: {msg} (slides.md was still generated)",
        }

    # Point Marp at an installed browser so it doesn't hang downloading Chromium.
    run_env = os.environ.copy()
    browser = _find_browser()
    if browser:
        run_env["CHROME_PATH"] = browser
        agent_log("Export Agent", "Using browser", browser)
    else:
        agent_log("Export Agent", "No Chrome/Edge found",
                  "Install Chrome or set CHROME_PATH; PDF/PPTX may fail", style="yellow")

    # Generate PDF
    agent_log("Export Agent", "Tool Call: Marp CLI", "Generating PDF...")
    try:
        result = _run_marp(marp_base, [str(md_file), "--pdf", "-o", str(pdf_path), "--allow-local-files"], env=run_env)
        if result.returncode != 0:
            errors.append(f"PDF: {result.stderr[:200]}")
            agent_log("Export Agent", "✗ PDF failed", result.stderr[:80], style="red")
        else:
            agent_log("Export Agent", "✓ PDF created", str(pdf_path))
    except Exception as e:
        errors.append(f"PDF: {str(e)}")
        agent_log("Export Agent", "✗ PDF error", str(e)[:80], style="red")

    # Generate PPTX
    agent_log("Export Agent", "Tool Call: Marp CLI", "Generating PPTX...")
    try:
        result = _run_marp(marp_base, [str(md_file), "--pptx", "-o", str(pptx_path), "--allow-local-files"], env=run_env)
        if result.returncode != 0:
            errors.append(f"PPTX: {result.stderr[:200]}")
            agent_log("Export Agent", "✗ PPTX failed", result.stderr[:80], style="red")
        else:
            agent_log("Export Agent", "✓ PPTX created", str(pptx_path))
    except Exception as e:
        errors.append(f"PPTX: {str(e)}")
        agent_log("Export Agent", "✗ PPTX error", str(e)[:80], style="red")

    if errors:
        status = f"Export completed with errors: {'; '.join(errors)}"
    else:
        status = "Export complete: PDF and PPTX generated"
    
    agent_log("Export Agent", "✓ Complete", status)
    
    return {
        "pdf_path": str(pdf_path) if pdf_path.exists() else "",
        "pptx_path": str(pptx_path) if pptx_path.exists() else "",
        "status": status
    }


# =============================================================================
# AGENT DICTIONARY FOR GRAPH
# =============================================================================

def get_agents():
    """Return dictionary of all agents for graph building."""
    return {
        "research_agent": research_agent,
        "content_agent": content_agent,
        "visual_decision_agent": visual_decision_agent,
        "image_prompt_agent": image_prompt_agent,
        "image_gen_agent": image_gen_agent,
        "assemble_markdown": assemble_markdown,
        "export_agent": export_agent,
    }

