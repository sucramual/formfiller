#!/bin/bash
# Simple wrapper script for form field extraction

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

usage() {
    cat << EOF
Usage: $(basename "$0") DOCUMENT [OPTIONS]

Simple wrapper for form field extraction using GPT models.

Arguments:
  DOCUMENT              Path to PDF or image file

Options:
  -h, --help           Show this help message
  -t, --template       Generate form filling template
  -v, --verbose        Show detailed progress
  -p, --pages PAGES    Specific pages to process (e.g., "1,3,5" or "1-3")
  -m, --model MODEL    Model to use (default: gpt-5-mini)

Examples:
  $(basename "$0") form.pdf
  $(basename "$0") form.pdf --template --verbose
  $(basename "$0") form.pdf --pages 1,3,5
  $(basename "$0") document.pdf --pages 1-3 --verbose
  $(basename "$0") form.pdf -m gpt-4o
  $(basename "$0") form.pdf -m gpt-4o-mini --pages 2

Environment:
  OPENAI_API_KEY       Required - Your OpenAI API key

EOF
    exit 0
}

# Check for help flag
if [[ "$1" == "-h" ]] || [[ "$1" == "--help" ]] || [[ $# -eq 0 ]]; then
    usage
fi

# Check if OPENAI_API_KEY is set
if [ -z "$OPENAI_API_KEY" ]; then
    echo -e "${RED}Error: OPENAI_API_KEY environment variable is not set${NC}"
    echo ""
    echo "Set it with:"
    echo "  export OPENAI_API_KEY='your-api-key-here'"
    echo ""
    exit 1
fi

# Parse arguments
DOCUMENT=""
TEMPLATE_FLAG=""
VERBOSE_FLAG=""
PAGES_FLAG=""
MODEL="gpt-5-mini"

while [[ $# -gt 0 ]]; do
    case $1 in
        -t|--template)
            TEMPLATE_FLAG="--generate-template"
            shift
            ;;
        -v|--verbose)
            VERBOSE_FLAG="-v"
            shift
            ;;
        -p|--pages)
            PAGES_FLAG="--pages $2"
            shift 2
            ;;
        -m|--model)
            MODEL="$2"
            shift 2
            ;;
        -*)
            echo -e "${RED}Unknown option: $1${NC}"
            usage
            ;;
        *)
            DOCUMENT="$1"
            shift
            ;;
    esac
done

# Check if document is provided
if [ -z "$DOCUMENT" ]; then
    echo -e "${RED}Error: No document specified${NC}"
    usage
fi

# Check if document exists
if [ ! -f "$DOCUMENT" ]; then
    echo -e "${RED}Error: Document not found: $DOCUMENT${NC}"
    exit 1
fi

# Run extraction
echo -e "${GREEN}Extracting form fields from: $(basename "$DOCUMENT")${NC}"
echo -e "Model: ${YELLOW}$MODEL${NC}"
echo ""

"$SCRIPT_DIR/extract_fields_gpt4o.py" \
    "$DOCUMENT" \
    --model "$MODEL" \
    $PAGES_FLAG \
    $TEMPLATE_FLAG \
    $VERBOSE_FLAG

exit_code=$?

if [ $exit_code -eq 0 ]; then
    echo ""
    echo -e "${GREEN}✓ Extraction completed successfully!${NC}"
else
    echo ""
    echo -e "${RED}✗ Extraction failed with exit code $exit_code${NC}"
fi

exit $exit_code
