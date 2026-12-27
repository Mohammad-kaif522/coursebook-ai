# Remaining limitations

1. **Not compliant with the offline requirement.** Written answers use a 20B cloud model. See the README.
2. **The 100-question benchmark is unfinished.** Groq allows 100 requests a day on this key. See PERFORMANCE_REPORT.md for what is and is not covered.
3. The benchmark questions, the code and the answer reviews were all produced by the same AI assistant. The held-out questions were frozen before the rewrite, but a second human reviewer would make the scores stronger.
4. Answer checks catch invented codes, numbers and capitalised terms. They cannot catch a wrong relationship written entirely in words that appear in the evidence.
5. The syllabus lists topics; it does not teach them. Explanations describe what is covered, not how an algorithm works.
6. Recall@1 is lower than in the original, because curriculum-table facts are placed first when a course is named. The right passages are in the first three to five.
7. Hinglish support is a small word list. Other languages, and questions in Tamil, are not supported.
8. The parser is specific to this PDF and refuses a different one.
9. Outcome-mapping grids (CO-PO tables) are not searchable.
10. Sessions and answers live in memory and are lost on restart. The server is for local demonstration, not public hosting.
