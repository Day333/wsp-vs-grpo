
## The task: BoolQ

Yes/no reading comprehension. Each problem gives a passage and a question; the answer is true or false. Practice rows have the fields `passage`, `question` and `answer` (a boolean). The model may generate at most $MAX_NEW_TOKENS new tokens per problem. An answer is correct when the grader extracts true/false (yes/no is accepted) and it matches the reference.
