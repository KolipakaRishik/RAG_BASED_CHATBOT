# RAG Chatbot Evaluation Report

## Configuration
- **Embedding Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **LLM Model:** `openai/gpt-oss-20b`
- **Top-K:** `4`
- **Similarity Threshold:** `0.45`
- **Test Cases Evaluated:** `15`

## Summary Metrics
- **Overall Pass Rate / Accuracy:** `100.0%` (15/15)
- **Retrieval Accuracy (In-Dataset Hit@K):** `100.0%`
- **Grounding Accuracy:** `100.0%`
- **Hallucination Count:** `0`
- **Average Latency:** `1716.0 ms`

## Test Results

# | Question | Type | Expected | Actual | Retrieved IDs | Top Score | Grounded? | Pass/Fail
--- | --- | --- | --- | --- | --- | --- | --- | ---
1 | What undergraduate engineering branches are offered at MITM? | factual | CSE, AI&DS, ECE, Mechanical, and Civil Engineering (B.Tech) | MITM offers the following undergraduate engineering branches: Computer S... | #1, #42, #30, #2 | 0.8024 | Yes | PASS
2 | What is the annual tuition fee for B.Tech in CSE? | factual | INR 1,65,000 per year for B.Tech CSE and AI&DS | The annual tuition fee for B.Tech in CSE is INR 1,65,000 per year. [Sour... | #17, #16, #8, #18 | 0.8142 | Yes | PASS
3 | When do online admissions open and close? | factual | Open March 15, close June 20; classes start August 1 | Online applications open on March 15 and close on June 20. [Source #13] | #13, #60, #12, #43 | 0.7057 | Yes | PASS
4 | What were the average and highest placement packages? | factual | Average CTC INR 7.8 LPA (CSE/AI&DS 9.4 LPA), highest INR 34.5 LPA | The 2025‑26 placement drive had an overall average CTC of INR 7.8 LPA, w... | #29, #32, #31, #34 | 0.6447 | Yes | PASS
5 | What is the NAAC accreditation grade of MITM? | factual | NAAC 'A+' grade with CGPA 3.42 out of 4.00 | MITM has an NAAC “A+” grade (CGPA 3.42 out of 4.00) valid through 2029. ... | #65, #64, #68, #35 | 0.8569 | Yes | PASS
6 | Where is the MITM campus located? | factual | Hinjewadi Phase II, Pune, Maharashtra 411057 | The MITM campus is located at Survey No. 42, Knowledge Park Road, Hinjew... | #58, #49, #42, #45 | 0.7387 | Yes | PASS
7 | What is the annual domestic hostel and mess fee? | factual | INR 92,000 (triple non-AC), INR 1,12,000 (twin non-AC), INR 1,... | For domestic students, the annual hostel fee including mess charges is: ... | #24, #74, #27, #18 | 0.7845 | Yes | PASS
8 | Does the institution help students find jobs? | paraphrased | Yes, Training & Placement Cell provides placement assistance a... | Yes, the Training & Placement (T&P) Cell helps students find jobs throug... | #31, #57, #39, #71 | 0.5220 | Yes | PASS
9 | Can students pay their yearly tuition in two parts? | paraphrased | Yes, two equal semester installments before July 25 and Januar... | Yes. Students may pay the annual fee in two equal semester installments—... | #20, #73, #37, #18 | 0.7136 | Yes | PASS
10 | How late is the library open during semester exams? | paraphrased | Extends to midnight during semester exams (regularly 8 AM to 1... | It extends to midnight during semester exams. [Source #40] | #40, #43, #55, #13 | 0.5930 | Yes | PASS
11 | Can high JEE Main percentiles reduce my tuition fees? | paraphrased | Meridian Merit Scholarship: 50% waiver (>=95 percentile), 25% ... | Yes, high JEE Main percentiles can reduce tuition fees through the Merid... | #35, #20, #36, #22 | 0.5250 | Yes | PASS
12 | What is the weather today? | out_of_dataset | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | #60, #52, #43, #29 | 0.1070 | No | PASS
13 | How do I apply for an Indian student visa? | out_of_dataset | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | #14, #16, #39, #36 | 0.4397 | No | PASS
14 | What is the hostel fee for international students? | near_miss | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | #24, #74, #27, #16 | 0.6555 | No | PASS
15 | Are there scholarships for international students? | near_miss | I could not find this information in the provided dataset. | I could not find this information in the provided dataset. | #36, #38, #39, #35 | 0.6163 | No | PASS

## Observations & Threshold Tuning
- **Chosen Parameters:** `TOP_K = 4`, `SIMILARITY_THRESHOLD = 0.45`.
- **In-Dataset & Paraphrased Queries:** Direct factual queries consistently score between ~0.64 and 0.86 cosine similarity, while semantic paraphrases (e.g., *"Does the institution help students find jobs?"*) retrieve the target FAQ record at ~0.52–0.71, clearing the 0.45 gate cleanly.
- **Pure Out-of-Dataset Queries:** Unrelated queries (weather at 0.11, student visa at 0.44) score below 0.45 and are blocked immediately at the similarity gate without invoking the LLM.
- **Near-Miss Queries:** Queries sharing high lexical overlap with domestic records (e.g., *"hostel fee for international students"*, *"scholarships for international students"*) pass cosine retrieval (~0.60–0.66) against domestic records, and the strict entity-condition grounding prompt rejects them with the exact fallback string.
