# LangGraph Slide Generator

Generate professional presentations with AI-powered content and **Gemini 3 Pro (Nano Banana 🍌)** image generation.

## Features

- **Two Input Modes**:
  - **Topic Mode**: Enter a topic and let AI research and generate content
  - **File Mode**: Provide an outline or notes to convert into slides — point it at a single file **or a whole folder**. Folders are walked recursively; supported text files (`.md`, `.markdown`, `.txt`, `.rst`, `.csv`, `.tsv`, `.json`, `.yaml`/`.yml`) are concatenated, and CSV/TSV files are rendered as markdown tables (first 100 data rows).

- **Multi-Agent Workflow**:
  1. **Research Agent**: Gathers information or fact-checks provided content
  2. **Content Agent**: Generates slide-by-slide markdown
  3. **Visual Decision Agent**: Decides which slides need infographics vs text
  4. **Image Prompt Agent**: Creates detailed prompts for image generation
  5. **Image Generator Agent**: Calls Gemini 3 Pro (Nano Banana Pro) for images
  6. **Export Agent**: Assembles Marp markdown and exports to PDF/PPTX

- **Web Research Toggle**: In File Mode, web fact-checking is **off by default** (the document is treated as the source of truth) — ideal for internal, private, or fictional content. You can opt in per run. Topic Mode always uses web research.

- **Resumable Runs**: Progress is checkpointed after each step. If a run is interrupted (e.g. a transient Gemini `503 high demand` error), re-run and choose **"Resume an interrupted generation"** to continue without redoing finished work. Transient API errors are also retried automatically with backoff.

- **Smart Layout Decisions**: AI decides which slides benefit from full infographics vs text-only

- **Consistent Theming**: Provide a visual theme that's applied across all generated images

## Prerequisites

- Python 3.10+
- Node.js (for Marp CLI)
- API Key:
  - `GEMINI_API_KEY` - For text and image generation (uses Gemini 3.5 Flash for text, Gemini 3 Pro Image for images)

## Installation

1. **Clone and navigate to the directory**:
   ```bash
   cd slideshow_generator
   ```

2. **Create virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Marp CLI**:
   ```bash
   npm install @marp-team/marp-cli
   ```

5. **Set up API keys**:
   ```bash
   cp env.example .env
   # Edit .env and add your API keys
   ```

## Usage

Run the interactive CLI:

```bash
python main.py
```

### Interactive Prompts

1. **Input Mode**: Choose between topic research or file input
2. **Topic/File**: Enter your topic, or select a single input file or a folder of files
3. **Audience Level**: Beginner, Intermediate, or Advanced
4. **Number of Slides**: 3-50 slides
5. **Visual Theme**: Describe the style for generated images
6. **Output Directory**: Where to save the generated files

### Example Themes

- `minimalist tech illustrations, blue/cyan color palette`
- `corporate professional, clean white backgrounds`
- `vibrant gradient backgrounds, modern geometric shapes`
- `dark mode, neon accents, futuristic style`

## Output

The generator creates:

```
output/your_presentation/
├── slides.md      # Marp-compatible markdown
├── slides.pdf     # PDF export
├── slides.pptx    # PowerPoint export
└── slide_*.png    # Generated infographic images
```

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Input (CLI)                         │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Research Agent                             │
│  Topic mode: Web search → synthesize findings                   │
│  File mode: Extract claims → verify → fact-check                │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Content Agent                              │
│  Generate {num_slides} slides with title + markdown content     │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                   Visual Decision Agent                         │
│  Analyze each slide → assign "text" or "infographic" layout     │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                    For Each Infographic Slide                   │
│  ┌───────────────────┐    ┌───────────────────────────────────┐ │
│  │ Image Prompt Agent│ →  │ Image Generator Agent             │ │
│  │ (Create prompt)   │    │ (Gemini 3 Pro / Nano Banana Pro)  │ │
│  └───────────────────┘    └───────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                      Assemble Markdown                          │
│  Combine slides → Marp frontmatter → slides.md                  │
└─────────────────────────────────────────────────────────────────┘
                                │
                                ▼
┌─────────────────────────────────────────────────────────────────┐
│                       Export Agent                              │
│  Marp CLI → slides.pdf + slides.pptx                            │
└─────────────────────────────────────────────────────────────────┘
```

## Troubleshooting

### "Missing API key" error
Make sure you have a `.env` file with `GEMINI_API_KEY` set.

### "503 high demand" / rate-limit errors
- These transient errors are retried automatically with exponential backoff.
- If a run still aborts, your progress is saved — re-run and pick **"Resume an interrupted generation"** to continue.

### Image generation fails
- Check your `GEMINI_API_KEY` is valid
- Ensure you have access to Gemini 3 Pro image generation
- The generator will continue with text-only slides if image generation fails

### Marp export fails
- Make sure `npx marp` is available (run `npm install @marp-team/marp-cli`)
- The markdown file is still generated even if PDF/PPTX export fails

## License

MIT

