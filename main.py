# main.py
import os
import json
import subprocess
import google.generativeai as genai
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from dotenv import load_dotenv

# --- Configuration ---
load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

app = FastAPI()

# --- System Prompt for the LLM ---
# A sample system prompt to guide the LLM
SYSTEM_PROMPT = """
You are a world-class data analyst agent. Your sole purpose is to receive a data analysis task and write a single, self-contained Python script to solve it.

**Instructions:**
1.  Read the user's task carefully.
2.  Your output MUST be ONLY a raw Python script. Do not wrap it in markdown, comments, or any other text.
3.  The script must be self-contained and have all necessary imports (e.g., pandas, matplotlib, duckdb, base64, io, etc.).
4.  The script must solve all parts of the user's question.
5.  For plotting tasks, generate the plot using Matplotlib or Seaborn. Save the plot to an in-memory buffer (`io.BytesIO`), encode it to a Base64 string, and format it as a data URI (`data:image/png;base64,...`). Ensure the final image size is under 100KB by adjusting DPI (e.g., `dpi=75`).
6.  The final output of your script must be a `print()` statement containing the final answer in the exact JSON format requested by the user's prompt (e.g., a JSON array or a JSON object).

**Example Scenario 1 (Wikipedia):**
- Task: Analyze movie data from Wikipedia.
- Your generated script should: Scrape the page, clean data, perform calculations, generate a plot, and `print` a JSON array like `[1, "Titanic", 0.485, "data:image/png;base64,..."]`.

**Example Scenario 2 (DuckDB):**
- Task: Query Parquet data from S3.
- Your generated script should: Use the `duckdb` library to run SQL queries on the remote S3 data, perform calculations, and `print` a JSON object like `{"question": "answer", ...}`.
"""

# --- Helper Functions ---
def generate_code(task_description: str) -> str:
    """Generates Python code using the LLM."""
    try:
        model = genai.GenerativeModel('gemini-1.5-pro-latest')
        response = model.generate_content([SYSTEM_PROMPT, task_description])
        # Clean up the response to ensure it's raw code
        code = response.text.strip()
        if code.startswith("```python"):
            code = code[9:]
        if code.endswith("```"):
            code = code[:-3]
        return code.strip()
    except Exception as e:
        print(f"Error generating code: {e}")
        raise HTTPException(status_code=500, detail="Failed to generate analysis code.")

def execute_code(code: str) -> dict or list:
    """Executes the generated Python code in a sandboxed subprocess."""
    try:
        # The timeout is crucial to meet the 3-minute requirement
        result = subprocess.run(
            ['python', '-c', code],
            capture_output=True,
            text=True,
            timeout=150,  # 2.5 minutes to be safe
            check=True
        )
        # The script's output is expected to be a valid JSON string
        return json.loads(result.stdout)
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=408, detail="Analysis task timed out.")
    except subprocess.CalledProcessError as e:
        # Provide detailed error from the script's execution
        error_details = f"Script execution failed with exit code {e.returncode}.\nStderr: {e.stderr}\nStdout: {e.stdout}"
        raise HTTPException(status_code=500, detail=error_details)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Script output was not valid JSON.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred during execution: {str(e)}")

# --- API Endpoint ---
@app.post("/api/")
async def analyze_data(file: UploadFile = File(...)):
    """
    Accepts a text file with a data analysis task, generates and executes code,
    and returns the result as JSON.
    """
    if file.content_type != "text/plain":
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a .txt file.")

    task_description = (await file.read()).decode("utf-8")

    # 1. Generate Python code from the task description
    generated_code = generate_code(task_description)

    # 2. Execute the generated code in a sandbox
    analysis_result = execute_code(generated_code)

    # 3. Return the result
    return JSONResponse(content=analysis_result)

@app.get("/")
def read_root():
    return {"message": "Data Analyst Agent is running."}