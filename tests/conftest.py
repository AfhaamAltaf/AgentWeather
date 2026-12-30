import os
import sys
import tempfile
from pathlib import Path

os.environ["SIMULATE"] = "1"         # before config is imported: tests never touch real services
os.environ["LOCAL_DIR"] = tempfile.mkdtemp()
os.environ["GROQ_API_KEY"] = os.environ["LLM_API_KEY"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
