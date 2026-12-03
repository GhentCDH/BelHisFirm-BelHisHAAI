from dataclasses import dataclass, field

# Sub-stages of table processing, in the order they run
TABLE_STEPS = ["crop", "transcribe", "structure", "parse", "excel"]
# The ones that run without asking: "parse" (addresses split by the gazetteer, gender, count in words to a number)
# is a post-processing step to run on purpose, also later on an existing output (--table-steps parse excel); without
# it the tables keep what the model read, as printed
DEFAULT_TABLE_STEPS = ["crop", "transcribe", "structure", "excel"]

@dataclass
class TableConfig:
    skip_tables: bool = False
    vllm_base_url: str = "http://localhost:8000/v1"
    vllm_model: str = "qwen3.6-35b-nvfp4"
    table_class_name: str = "Table"
    caption_class_name: str = "Caption"
    caption_max_gap: int = 40
    caption_min_overlap: float = 0.3
    header_class_name: str = "Section-header"
    text_class_name: str = "Text"
    title_max_gap: float = 0.15         # a Section-header or Text box up to this share of the page height above a table can be its title
    title_text_candidates: int = 3      # without Caption or Section-header: the nearest Text boxes above a table read as possible title
    title_text_max_words: int = 8       # a Text box is a title when it has at most this many words and one of title_words
    # Words of a table title (compared without case, accents and punctuation), e.g. "ACTIF." or "Compte de profits et pertes"
    title_words: list[str] = field(default_factory=lambda: [
        "actif", "passif", "debit", "credit", "doit", "avoir", "bilan", "profits et pertes", "pertes et profits",
        "actief", "passief", "debet", "balans", "winst en verlies", "verlies en winst",
    ])
    heading_max_gap: float = 0.35       # statement heading: a Section-header with a year up to this share of the page height above a table
    heading_candidates: int = 3         # statement heading: the nearest Section-headers above a table that are read for a year
    nested_overlap: float = 0.8         # a table box with this share of its area inside a bigger one is a duplicate of it
    crop_margin: int = 0
    steps: list[str] = field(default_factory=lambda: list(DEFAULT_TABLE_STEPS))
    # GLM-OCR server (src/utils/start_glm_ocr_vllm.sh), None = GLM-OCR in-process (also the fallback when unreachable)
    glm_url: str | None = "http://localhost:8100/v1"
    glm_checkpoint: str | None = None   # GLM-OCR checkpoint (folder or Hugging Face id) for headers, body OCR and tables, None = DEFAULT_MODEL_ID (src/belhisapp/glm_checkpoint.py)
    structuring_concurrency: int = 8    # structuring calls in flight against the vLLM server at once
    focus_shareholders: bool = False    # only keep an image copy next to the JSON of shareholder registers
    # Also read every table crop with GLM-OCR's "Table Recognition:" (HTML cells, see pipeline/tables/grid_read.py):
    # the structuring then gets the cells next to the plain text, to put every value in its row and column
    grid_read: bool = True
