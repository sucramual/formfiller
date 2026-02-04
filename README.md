# FormFiller - AI-Powered Form Field Extraction

Extract form fields from any document (PDF, images, scans) using OpenAI's vision models.

## Features

✅ **Vision-based extraction** - Works on any document type
✅ **Structured JSON output** - Guaranteed schema with Pydantic
✅ **Multi-page support** - Process entire PDFs or specific pages
✅ **Template generation** - Auto-generate fillable form templates
✅ **Fast & accurate** - ~1-2s per page with GPT-5-mini

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set API Key

```bash
export OPENAI_API_KEY='your-api-key-here'
```

### 3. Extract Fields

```bash
# Simple usage
./extract_form.sh document.pdf

# With options
./extract_form.sh document.pdf --verbose --pages 1-3 --template
```

## Usage

### Basic Commands

```bash
# Extract all pages
./extract_form.sh form.pdf

# Extract specific pages
./extract_form.sh form.pdf --pages 1,3,5

# Extract page range with verbose output
./extract_form.sh form.pdf --pages 1-3 --verbose

# Generate template for form filling
./extract_form.sh form.pdf --template

# Use different model
./extract_form.sh form.pdf -m gpt-4o
```

### Direct Python Usage

```bash
# Basic
python extract_fields_gpt.py document.pdf

# With options
python extract_fields_gpt.py document.pdf -v --pages 1-3 --generate-template

# Custom output
python extract_fields_gpt.py document.pdf -o output.json -m gpt-5-mini
```

## Output

### Extracted Fields JSON

```json
{
  "metadata": {
    "document_file": "form.pdf",
    "extraction_timestamp": "2026-02-03T12:00:00",
    "total_fields": 15,
    "model": "gpt-5-mini"
  },
  "fields": [
    {
      "field_name": "employee_name",
      "field_type": "text",
      "label": "Employee Name",
      "required": true,
      "current_value": null,
      "options": null,
      "page": 1
    }
  ]
}
```

### Form Template (Optional)

```json
{
  "form_data": {
    "employee_name": "",
    "hire_date": "YYYY-MM-DD",
    "full_time": false
  }
}
```

## Options

| Flag | Description |
|------|-------------|
| `-v, --verbose` | Show detailed progress and token usage |
| `-p, --pages` | Specify pages to process (e.g., `1,3,5` or `1-3`) |
| `-m, --model` | Model to use (default: `gpt-5-mini`) |
| `-t, --template` | Generate form filling template |
| `-o, --output` | Custom output file path |

## Supported Field Types

- Text fields, text areas
- Checkboxes, radio buttons
- Dropdowns, select menus
- Date fields
- Email, phone, number fields
- Signature fields

## Cost

**GPT-5-mini** (default):
- ~$0.01 per page
- Fast (1-2s per page)

**GPT-4o** (higher accuracy):
- ~$0.05 per page
- Better for complex forms

## How It Works

1. Converts PDF pages to images (150 DPI)
2. Sends images to OpenAI's vision model
3. AI analyzes document visually
4. Extracts fields with structured output (Pydantic)
5. Returns validated JSON

## Requirements

- Python 3.8+
- OpenAI API key
- Dependencies: `openai`, `pydantic`, `Pillow`, `PyMuPDF`

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or PR.
