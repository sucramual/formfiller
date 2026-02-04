#!/usr/bin/env python3
"""
Form Field Extractor using GPT-4o-mini with Structured Outputs

Extracts form fields from PDF/image documents using OpenAI's vision models
with structured JSON output.
"""

import argparse
import json
import sys
import base64
from pathlib import Path
from datetime import datetime
from typing import List, Optional
from io import BytesIO

try:
    from openai import OpenAI
    from pydantic import BaseModel
except ImportError:
    print("Error: Required libraries not found.", file=sys.stderr)
    print("Install with: pip install openai pydantic", file=sys.stderr)
    sys.exit(1)

try:
    from PIL import Image
    import fitz  # PyMuPDF
except ImportError:
    print("Error: Image processing libraries not found.", file=sys.stderr)
    print("Install with: pip install Pillow PyMuPDF", file=sys.stderr)
    sys.exit(1)


# Define structured output schema using Pydantic
class FormField(BaseModel):
    """Schema for a single form field"""
    field_name: str
    field_type: str  # text, checkbox, radio, dropdown, date, signature, etc.
    label: str
    required: bool
    current_value: Optional[str] = None
    options: Optional[List[str]] = None
    page: Optional[int] = None


class FormFieldExtraction(BaseModel):
    """Schema for complete form extraction"""
    fields: List[FormField]


def image_to_base64(image: Image.Image) -> str:
    """Convert PIL Image to base64 string."""
    buffered = BytesIO()
    image.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


def pdf_to_images(pdf_path: str, dpi: int = 150) -> List[Image.Image]:
    """Convert PDF pages to PIL Images."""
    images = []
    pdf_document = fitz.open(pdf_path)

    for page_num in range(len(pdf_document)):
        page = pdf_document[page_num]
        # Convert to image with specified DPI
        zoom = dpi / 72  # 72 DPI is the default
        mat = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=mat)

        # Convert to PIL Image
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)

    pdf_document.close()
    return images


def extract_form_fields(
    image: Image.Image,
    client: OpenAI,
    model: str = "gpt-5-mini",
    page_num: Optional[int] = None,
    verbose: bool = False
) -> tuple[FormFieldExtraction, dict]:
    """
    Extract form fields from document image using vision models with structured outputs.

    Args:
        image: PIL Image of the document
        client: OpenAI client instance
        model: Model to use (default: gpt-5-mini)
        page_num: Page number for tracking
        verbose: Print timing and token metrics

    Returns:
        Tuple of (FormFieldExtraction, metrics_dict)
        metrics_dict contains timing and token usage information
    """
    import time

    # Convert image to base64
    img_base64 = image_to_base64(image)

    # Construct optimized prompt for form field extraction (GPT-5.2 best practices)
    prompt = """Extract all form fields from this document image.

<extraction_instructions>
- Identify EVERY visible form field
- For fields not present or unclear: set value to null (do not guess)
- Be precise about field types and properties
</extraction_instructions>

<output_format>
Return JSON with fields array. For each field provide:
- field_name: descriptive snake_case name
- field_type: text|checkbox|radio|dropdown|date|signature|email|phone|number
- label: exact visible label text
- required: true/false (look for asterisks, "required" text)
- current_value: pre-filled value if visible, else null
- options: array of choices for radio/checkbox/dropdown, else null
</output_format>"""

    # Start timing
    start_time = time.time()

    # Use Responses API with Pydantic parsing
    response = client.responses.parse(
        model=model,
        input=[  # 'input' not 'messages' in Responses API
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_image",  # Type is 'input_image' in Responses API
                        "image_url": f"data:image/png;base64,{img_base64}"  # But field is still 'image_url'!
                    },
                    {
                        "type": "input_text",  # Type is 'input_text' in Responses API
                        "text": prompt
                    }
                ]
            }
        ],
        reasoning={
            "effort": "minimal"  # Fast extraction task
        },
        text_format=FormFieldExtraction,  # Pydantic model for parsing
        max_output_tokens=4096,
    )

    # End timing
    end_time = time.time()
    total_time = end_time - start_time

    # Extract detailed metrics (Responses API uses input_tokens/output_tokens)
    usage = response.usage
    reasoning_tokens = 0
    if hasattr(usage, 'output_tokens_details') and usage.output_tokens_details:
        reasoning_tokens = getattr(usage.output_tokens_details, 'reasoning_tokens', 0)

    metrics = {
        "time": total_time,
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": usage.total_tokens,
    }

    if verbose:
        token_breakdown = f"{usage.input_tokens:,}in + {usage.output_tokens:,}out"
        if reasoning_tokens > 0:
            token_breakdown += f" ({reasoning_tokens:,}r)"
        token_breakdown += f" = {usage.total_tokens:,}"
        print(f"    Time: {total_time:.2f}s | Tokens: {token_breakdown}")

    # Extract structured output
    extraction = response.output_parsed

    # Add page number to each field
    if page_num is not None:
        for field in extraction.fields:
            field.page = page_num

    return extraction, metrics


def process_document(
    file_path: str,
    client: OpenAI,
    model: str = "gpt-5-mini",
    verbose: bool = False,
    pages: Optional[List[int]] = None
) -> List[FormField]:
    """
    Process a document (PDF or image) and extract all form fields.

    Args:
        file_path: Path to document file
        client: OpenAI client instance
        model: Model to use
        verbose: Print detailed progress
        pages: List of specific page numbers to process (1-indexed). None = all pages

    Returns:
        List of FormField objects
    """
    file_path_obj = Path(file_path)

    if verbose:
        print(f"Processing: {file_path_obj.name}")

    # Load images
    if file_path.lower().endswith('.pdf'):
        if verbose:
            print("Converting PDF to images...")
        images = pdf_to_images(file_path, dpi=150)
        if verbose:
            print(f"✓ Converted {len(images)} page(s)")
    else:
        # Single image file
        img = Image.open(file_path).convert('RGB')
        images = [img]
        if verbose:
            print("✓ Image loaded")

    # Extract fields from each page
    all_fields = []
    all_metrics = []

    # Determine which pages to process
    pages_to_process = pages if pages else list(range(1, len(images) + 1))

    if verbose:
        if pages:
            print(f"\nExtracting form fields from {len(pages_to_process)} specified page(s): {pages_to_process}")
        else:
            print(f"\nExtracting form fields from {len(images)} page(s)...")
        print("=" * 60)

    for page_num, image in enumerate(images, 1):
        # Skip if not in pages_to_process
        if page_num not in pages_to_process:
            continue

        if verbose:
            print(f"\nProcessing page {page_num}/{len(images)}...")

        try:
            extraction, metrics = extract_form_fields(image, client, model, page_num, verbose=verbose)
            all_metrics.append(metrics)

            if extraction.fields:
                if verbose:
                    print(f"    ✓ Found {len(extraction.fields)} field(s)")
                all_fields.extend(extraction.fields)
            else:
                if verbose:
                    print(f"    ⚠ No fields found")

        except Exception as e:
            print(f"✗ Error processing page {page_num}: {e}", file=sys.stderr)

    if verbose:
        print("\n" + "=" * 60)
        print(f"✓ Total fields extracted: {len(all_fields)}")

        # Aggregate metrics with breakdown
        if all_metrics:
            total_time = sum(m['time'] for m in all_metrics)
            total_input = sum(m['input_tokens'] for m in all_metrics)
            total_output = sum(m['output_tokens'] for m in all_metrics)
            total_reasoning = sum(m['reasoning_tokens'] for m in all_metrics)
            total_tokens = sum(m['total_tokens'] for m in all_metrics)

            print(f"\n📊 Summary:")
            print(f"  Time: {total_time:.1f}s total | {total_time/len(all_metrics):.1f}s avg")
            print(f"  Tokens: {total_tokens:,} total ({total_input:,}in + {total_output:,}out)", end="")
            if total_reasoning > 0:
                print(f" | {total_reasoning:,} reasoning")
            else:
                print()
        print()

    return all_fields


def save_to_json(
    fields: List[FormField],
    output_path: str,
    input_file: str,
    model: str,
    pretty: bool = True
) -> None:
    """Save extracted fields to JSON file."""
    # Convert Pydantic models to dict
    fields_data = [field.model_dump() for field in fields]

    # Build output structure
    output = {
        'metadata': {
            'document_file': Path(input_file).name,
            'document_path': str(Path(input_file).resolve()),
            'extraction_timestamp': datetime.now().isoformat(),
            'total_fields': len(fields_data),
            'model': model,
            'extractor': 'gpt4o-structured-output',
            'version': '1.0.0'
        },
        'fields': fields_data
    }

    # Write to file
    with open(output_path, 'w', encoding='utf-8') as f:
        if pretty:
            json.dump(output, f, indent=2, ensure_ascii=False)
        else:
            json.dump(output, f, ensure_ascii=False)

    print(f"✓ Saved to: {output_path}")


def generate_form_template(fields: List[FormField], output_path: str) -> None:
    """Generate a form filling template with placeholder values."""
    template = {"form_data": {}}

    for field in fields:
        field_name = field.field_name
        field_type = field.field_type.lower()

        # Add placeholder values based on field type
        if field_type == 'checkbox':
            template["form_data"][field_name] = False
        elif field_type == 'radio':
            template["form_data"][field_name] = field.options[0] if field.options else ""
        elif field_type == 'date':
            template["form_data"][field_name] = "YYYY-MM-DD"
        elif field_type in ['dropdown', 'select']:
            template["form_data"][field_name] = field.options[0] if field.options else ""
        else:
            template["form_data"][field_name] = ""

    # Save template
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(template, f, indent=2, ensure_ascii=False)

    print(f"✓ Generated template: {output_path}")


def parse_page_numbers(pages_str: str) -> List[int]:
    """
    Parse page number specification string into list of page numbers.

    Supports formats:
    - "1,3,5" - specific pages
    - "1-3" - page range
    - "1,3-5,7" - mixed

    Args:
        pages_str: Page specification string

    Returns:
        Sorted list of unique page numbers (1-indexed)
    """
    if not pages_str:
        return None

    page_numbers = set()

    for part in pages_str.split(','):
        part = part.strip()
        if '-' in part:
            # Range like "1-3"
            start, end = part.split('-')
            page_numbers.update(range(int(start), int(end) + 1))
        else:
            # Single page
            page_numbers.add(int(part))

    return sorted(page_numbers)


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Extract form fields from documents using GPT models with structured outputs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s document.pdf
  %(prog)s form.png -o fields.json -v
  %(prog)s document.pdf -m gpt-4o --generate-template
  %(prog)s document.pdf --pages 1,3,5
  %(prog)s document.pdf --pages 1-3 --verbose
  %(prog)s form.pdf -m gpt-4o-mini --pages 2

Environment:
  OPENAI_API_KEY    OpenAI API key (required)
        """
    )

    parser.add_argument(
        'document',
        help='Path to document file (PDF or image)'
    )

    parser.add_argument(
        '-o', '--output',
        help='Output JSON file path (default: <input>_fields.json)',
        default=None
    )

    parser.add_argument(
        '-m', '--model',
        help='OpenAI model to use (default: gpt-5-mini)',
        default='gpt-5-mini'
    )

    parser.add_argument(
        '-p', '--pages',
        help='Specific page numbers to process (comma-separated, 1-indexed). Example: 1,3,5 or 1-3',
        default=None
    )

    parser.add_argument(
        '-v', '--verbose',
        help='Print detailed progress information',
        action='store_true'
    )

    parser.add_argument(
        '--generate-template',
        help='Generate a form filling template',
        action='store_true'
    )

    parser.add_argument(
        '--no-pretty',
        help='Compact JSON output (default: pretty-printed)',
        action='store_true'
    )

    return parser.parse_args()


def main():
    """Main entry point."""
    args = parse_arguments()

    # Validate input file
    doc_path = Path(args.document)
    if not doc_path.exists():
        print(f"Error: Document not found: {args.document}", file=sys.stderr)
        sys.exit(1)

    if not doc_path.is_file():
        print(f"Error: Path is not a file: {args.document}", file=sys.stderr)
        sys.exit(1)

    # Initialize OpenAI client
    try:
        client = OpenAI()  # Uses OPENAI_API_KEY from environment
    except Exception as e:
        print(f"Error: Failed to initialize OpenAI client: {e}", file=sys.stderr)
        print("Make sure OPENAI_API_KEY is set in your environment.", file=sys.stderr)
        sys.exit(1)

    # Determine output path
    if args.output:
        output_path = args.output
    else:
        output_path = str(doc_path.parent / f"{doc_path.stem}_fields.json")

    # Parse page numbers if specified
    pages_list = None
    if args.pages:
        try:
            pages_list = parse_page_numbers(args.pages)
            if args.verbose:
                print(f"Will process pages: {pages_list}\n")
        except Exception as e:
            print(f"Error: Invalid page specification '{args.pages}': {e}", file=sys.stderr)
            sys.exit(1)

    if args.verbose:
        print("=" * 60)
        print("GPT-4o Form Field Extractor (Structured Outputs)")
        print("=" * 60)
        print(f"Model: {args.model}\n")

    # Process document
    try:
        fields = process_document(
            str(doc_path),
            client,
            model=args.model,
            verbose=args.verbose,
            pages=pages_list
        )

        if not fields:
            print(f"Warning: No form fields extracted from {args.document}")
            sys.exit(2)

        # Save to JSON
        save_to_json(
            fields,
            output_path,
            str(doc_path),
            args.model,
            pretty=not args.no_pretty
        )

        # Generate template if requested
        if args.generate_template:
            template_path = str(doc_path.parent / f"{doc_path.stem}_template.json")
            generate_form_template(fields, template_path)

        # Print summary
        print(f"\n✓ Extracted {len(fields)} fields from {doc_path.name}")

        if args.verbose:
            # Count field types
            field_types = {}
            for field in fields:
                ft = field.field_type
                field_types[ft] = field_types.get(ft, 0) + 1

            print("\nField types found:")
            for ft, count in sorted(field_types.items()):
                print(f"  {ft}: {count}")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user", file=sys.stderr)
        sys.exit(130)
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
