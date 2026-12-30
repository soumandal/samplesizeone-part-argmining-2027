"""Prompt rendering identical to the PART data format."""
HDR = ("The following is a reasoning puzzle. Witnesses should always be believed\n"
       "unless there is believable testimony that they are {rule}. Now consider the\n"
       "following facts:\n\n")
BIN_Q = 'Final question: can we believe that {claim}?\nEnd your answer with: "Answer: yes or no".'
MUL_Q = ('Final question: which witnesses can be believed?\n'
         'End your answer with: "Answer: list of names that can be believed".\n'
         "E.g. Answer: ['Alice', 'Bob']")

def render(rule, lines, question):
    """lines: list of (witness, statement-text)."""
    body = "\n".join(f"Witness {w} says that {s}" for w, s in lines)
    return HDR.format(rule=rule) + body + "\n\n" + question
