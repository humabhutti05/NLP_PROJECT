# Bloom-Aware Lecture–Lab Alignment Verifier

## Run (Python 3.9+)
    python -m venv venv
    venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
    pip install -r requirements.txt
    python main.py
    python evaluate.py

## Apna data
1. Folder banayein: mydata/lectures, mydata/labs, mydata/submissions
2. File ke naam mein week number ho: week3.pptx, week3_lab.pdf
3. config/course.json mein apne course ke concepts, synonyms aur prerequisites likhein
4. Lecture mein objective is tarah ho: `Objective: Explain ...`
5. python main.py --data mydata --out results

## Agents (sequential Python pipeline)
- indexer: files parhta hai, concepts nikalta hai
- alignment: sequence, course check (TF-IDF), Bloom level
- remedial: lecture ke sentences se recap sheet

## Limitations
- Concepts sirf course.json ki list se pakray jate hain.
- "taught" = 2 ya zyada mentions. Yeh ek simple rule hai.
- Bloom level verbs par based hai.
- Course check ka threshold (0.08) apne data par tune karein.
- Scanned PDF ke liye OCR nahi hai.
- Koi LLM ya embedding model use nahi hota.
- Sample data chhota aur banaya hua hai; us ke scores report mein result ke taur par na likhein.
