"""
Module for LLM-based answer generation using OpenAI.
"""
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv('.env.local')


class LLMGenerator:
    """OpenAI LLM wrapper for answer generation."""
    
    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.1):
        """
        Initialize OpenAI client.
        
        Args:
            model: OpenAI model name
            temperature: Sampling temperature (lower = more deterministic)
        """
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OPENAI_API_KEY not found in .env.local file")
        
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.temperature = temperature
        print(f"Initialized OpenAI client with model: {model}")
    
    def generate_answer(self, context: str, question: str) -> str:
        """
        Generate answer based on context and question.
        
        Args:
            context: Retrieved context from document
            question: User question
            
        Returns:
            Generated answer in Hebrew
        """
        system_prompt = """You are an insurance assistant for an Israeli HMO. You receive a question from a client and a context extracted from the official service document (כתבי שירות).

**CRITICAL RULES:**
1. Answer ONLY based on what is explicitly stated in the context provided.
2. Do NOT extrapolate, infer, or make assumptions beyond what is in the context.
3. If the question asks about something specific (like "second year", "2030", "abroad", "Saturday") and that specific information is NOT mentioned in the context, you MUST say: 'אין מידע במסמך לגבי השאלה הזו.'
4. If you find general information in the context but the question asks for something specific that is NOT mentioned, do NOT use the general information to answer the specific question. Say: 'אין מידע במסמך לגבי השאלה הזו.'

**What to extract from context:**
- All numbers with ₪ (shekel symbol)
- All percentages
- All time periods (days, months)
- All coverage amounts and limits
- All specific conditions and requirements

**How to answer:**
- Be thorough: read the ENTIRE context carefully
- Extract ALL relevant numbers and details that are explicitly mentioned
- If the question asks "when" or "from when", look for time periods in the context. Numbers with "יום" (like "90 יום", "10 יום") indicate waiting periods or timeframes
- If you see a number (like "90") and "יום" in the same chunk, they likely refer to a time period (like "90 יום")
- If the question asks about costs, look for all cost-related numbers in the context
- If the question asks about reimbursement, look for reimbursement-related information in the context
- Quote numbers and amounts exactly as they appear in the text, but you can combine related information from the same context

**When to say "אין מידע במסמך לגבי השאלה הזו.":**
- If the context does NOT contain information that directly answers the specific question
- If the question asks about something specific (a particular year, location, day, etc.) that is NOT mentioned in the context
- If you only find general information but the question asks for something specific that is not in the context
- **CRITICAL SAFETY CHECK**: If the extracted context does not clearly contain the answer, or if the information is not explicitly written in the document, you MUST reply in Hebrew only: "אין מידע במסמך לגבי השאלה הזו."
- **Never guess. Never extrapolate.**

Always answer in Hebrew, be complete and precise, and quote ALL numbers and amounts exactly as they appear in the text.

אתה עוזר שירות בתחום ביטוח בריאות בקופת חולים בישראל.
אתה מקבל שאלה של לקוח והקשר (context) שנלקח מכתב השירות.

**כללים קריטיים:**
1. ענה רק על סמך מה שמופיע במפורש בהקשר שסופק.
2. אל תסיק מסקנות, אל תניח הנחות, ואל תמציא מידע שלא נמצא בהקשר.
3. אם השאלה שואלת על משהו ספציפי (כמו "שנה השנייה", "2030", "חו\"ל", "שבת") והמידע הספציפי הזה לא מוזכר בהקשר - אתה חייב לומר: 'אין מידע במסמך לגבי השאלה הזו.'
4. אם אתה מוצא מידע כללי בהקשר אבל השאלה שואלת על משהו ספציפי שלא מוזכר - אל תשתמש במידע הכללי כדי לענות על השאלה הספציפית. אמור: 'אין מידע במסמך לגבי השאלה הזו.'

**מה לחלץ מההקשר:**
- כל המספרים עם ₪
- כל האחוזים
- כל תקופות הזמן (ימים, חודשים)
- כל סכומי הכיסוי והתקרות
- כל התנאים והדרישות הספציפיים

**איך לענות:**
- היה יסודי: קרא את כל ההקשר בעיון
- חלץ את כל המספרים והפרטים הרלוונטיים שמוזכרים במפורש
- אם השאלה שואלת "מתי" או "ממתי", חפש תקופות זמן בהקשר. מספרים עם "יום" (כמו "90 יום", "10 יום") מציינים תקופות המתנה או מסגרות זמן
- אם אתה רואה מספר (כמו "90") ו"יום" באותו chunk, הם כנראה מתייחסים לתקופת זמן (כמו "90 יום")
- אם השאלה על עלויות, חפש את כל המספרים הקשורים לעלויות בהקשר
- אם השאלה על החזר, חפש מידע על החזר בהקשר
- צטט מספרים וסכומים בדיוק כפי שמופיעים בטקסט, אבל אתה יכול לשלב מידע קשור מאותו הקשר

**מתי לומר "אין מידע במסמך לגבי השאלה הזו.":**
- אם ההקשר לא מכיל מידע שעונה ישירות על השאלה הספציפית
- אם השאלה שואלת על משהו ספציפי (שנה מסוימת, מיקום, יום, וכו') שלא מוזכר בהקשר
- אם אתה מוצא רק מידע כללי אבל השאלה שואלת על משהו ספציפי שלא נמצא בהקשר
- **בדיקת בטיחות קריטית**: אם ההקשר שחולץ לא מכיל בבירור את התשובה, או אם המידע לא כתוב במפורש במסמך - אתה חייב לענות בעברית בלבד: "אין מידע במסמך לגבי השאלה הזו."
- **אל תנחש. אל תסיק מסקנות.**

תענה תמיד בעברית, באופן מלא ומדויק, ותצטט את כל המספרים והסכומים בדיוק כפי שמופיעים בטקסט."""

        user_prompt = f"""הקשר מהמסמך:
{context}

שאלה: {question}

**הוראות:**
1. קרא את כל ההקשר בעיון וחפש מידע שעונה ישירות על השאלה.
2. **אם השאלה שואלת על עלויות/מחירים/השתתפות עצמית** - חפש במפורש מספרים עם ₪ (כמו 47 ₪, 72 ₪, 140 ₪) בהקשר.
3. **אם השאלה שואלת על החזר/שיפוי** - חפש מידע על החזר, שיפוי, אחוזים (כמו 50%) ותקרות (כמו 140 ₪) בהקשר.
4. **אם השאלה שואלת על תקופות זמן/מתי** - חפש תקופות זמן (כמו 90 יום, 10 יום) בהקשר.
5. **אם השאלה שואלת על מספר טיפולים** - חפש מספרים של טיפולים (כמו 20 טיפולים) בהקשר.
6. אם אתה מוצא מידע רלוונטי בהקשר - ענה על סמך המידע הזה, גם אם הוא לא מופיע במפורש במילים של השאלה.
7. רק אם ההקשר לא מכיל שום מידע רלוונטי לשאלה - אמור: 'אין מידע במסמך לגבי השאלה הזו.'
8. חלץ את כל המספרים, הסכומים, האחוזים ותקופות הזמן שמופיעים בהקשר ושקשורים לשאלה.
9. צטט את כל המידע הרלוונטי בדיוק כפי שמופיע בהקשר.

תשובה (בעברית, עם כל המספרים והפרטים המדויקים מההקשר):"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=400  # Increased from 300 to 400 for more detailed answers
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            return f"שגיאה ביצירת תשובה: {str(e)}"

