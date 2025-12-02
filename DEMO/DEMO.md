# DEMO – API demonstration for Nogamy Home Assignment

This file explains the demo executed via the FastAPI server and why Hebrew 
text appears reversed in the terminal output.

----------------------------------------------------
1. Why is Hebrew reversed in the terminal output?
----------------------------------------------------

Hebrew is a Right-to-Left (RTL) language, and most terminals (zsh, bash,
VSCode Terminal, macOS Terminal) do not support proper RTL rendering.

As a result:
- letters appear in reversed order,
- sentences look mirrored,
- punctuation is displaced.

This is **only a visual display issue** in the terminal.  
The API, FAISS retrieval, embeddings, PDF parsing, and LLM generation 
are all correct and operate with the proper Hebrew text internally.

When testing the API via Swagger UI, Postman, or when printing JSON in 
a web interface, Hebrew appears in the correct orientation.

----------------------------------------------------
2. Demo commands and correct output (LTR)
----------------------------------------------------

Below is the exact demo that was executed.  
The terminal shows the text reversed visually, but here it appears 
in the correct left-to-right order for clarity.

----------------------------------
Health check
----------------------------------
curl http://localhost:8000/health
→ {"status": "ok"}

----------------------------------
Load document
----------------------------------
curl -X POST "http://localhost:8000/load_document" \
  -H "Content-Type: application/json" \
  -d '{"id": "demo123", "filename": "כתב שירות רפואה משלימה.pdf"}'

→ {"status": "loaded", "id": "demo123"}

----------------------------------
Question 1 – כמה יעלה לי ביטוח טיפולי אקופונקטורה?
----------------------------------
→ Returns a correct extracted answer:
עלות הביטוח עבור טיפולי אקופונקטורה היא חלק מהעלות הכוללת...
(Full answer included in screenshot)

----------------------------------
Question 2 – ממתי ניתן לקבל החזר על הטיפול באקופונקטורה?
----------------------------------
→ Returns waiting period:
לאחר תום תקופת האכשרה שהיא 90 יום...

----------------------------------
Question 3 – האם מקבלים החזר מלא על הטיפולים?
----------------------------------
→ Returns partial coverage explanation:
קבלת השירות מנותן שירות שבהסכם היא כיסוי מלא בכפוף להשתתפות עצמית...

----------------------------------
Question 4 – כמה טיפולים מכוסים?
----------------------------------
→ Returns:
20 טיפולים בשנה אחת, כולל פגישת ייעוץ.

----------------------------------
Question 5 (no answer in document)
"⁣כמה עולה ביטוח בשנת 2030?"
----------------------------------
→ Returns safety fallback:
"⁣אין מידע במסמך לגבי השאלה הזו."

----------------------------------
Get last answer
----------------------------------
curl http://localhost:8000/result/demo123
→ Same last answer as above.

----------------------------------------------------
3. Conclusion
----------------------------------------------------

✔ PDF loading, chunking, embeddings, FAISS retrieval, re-ranking, and LLM generation all work correctly.  
✔ The reversed Hebrew text in the terminal is an expected display limitation and does NOT affect the system.  
✔ All answers appear correctly and consistently formatted when rendered outside the terminal (e.g., Swagger UI or JSON viewers).


