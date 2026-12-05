
## The task: ARC-Challenge

Grade-school science multiple-choice questions, mostly with four options. Practice rows have the fields `question`, `choices` (`label`, `text`) and `answerKey`. Options are always shown to the model as letters A, B, C, ...; numeric labels are converted to letters. The model may generate at most $MAX_NEW_TOKENS new tokens per problem. An answer is correct when the grader extracts one option letter and it matches the reference.
