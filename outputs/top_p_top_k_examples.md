# Top P Top K Experiment Results

**Generated on:** 2025-10-06 12:02:18

---

## Experiment: top_p=0.5, temperature=0.8, max_tokens=100

**Prompt:** List 5 synonyms for happy.

**Parameters:** 
{
  "top_p": 0.5,
  "temperature": 0.8,
  "max_tokens": 100
}

text

**Output:**
Synonyms for happy. Happy-to-be-happy.

Synonyms for happy. Happy-to-be-happy. Happy-to-be-happy.

Synonyms for happy. Happy-to-be-happy. Happy-to-be-happy.

Synonyms for happy. Happy-to-be-happy. Happy-to-be-happy.

Synonyms for happy. Happy-to-be-happy. Happy

text

**Notes:** Top-p sampling with p=0.5. Controls cumulative probability threshold.

---

## Experiment: top_p=1.0, temperature=0.8, max_tokens=100

**Prompt:** List 5 synonyms for happy.

**Parameters:** 
{
  "top_p": 1.0,
  "temperature": 0.8,
  "max_tokens": 100
}

text

**Output:**
(I'm not sure where to start and start)

Synonyms of happy are:

a)

b)

c)

d)

(1)

2)

3)

a)

b)

c)

d)

(2)

text

**Notes:** Top-p sampling with p=1.0. Controls cumulative probability threshold.

---

## Experiment: top_k=1, temperature=0.8, max_tokens=100

**Prompt:** List 5 synonyms for happy.

**Parameters:** 
{
  "top_k": 1,
  "temperature": 0.8,
  "max_tokens": 100
}

text

**Output:**
Synonyms for happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy. Happy

text

**Notes:** Top-k sampling with k=1. Limits to top 1 most probable tokens.

---

## Experiment: top_k=50, temperature=0.8, max_tokens=100

**Prompt:** List 5 synonyms for happy.

**Parameters:** 
{
  "top_k": 50,
  "temperature": 0.8,
  "max_tokens": 100
}

text

**Output:**
(1/2)"I really feel like I've been doing this for more than a decade," said Mireille, who told me that her name is "Mireille " for "M-B" in French. "I've been living my life. I think I put a lot of effort into my life and have always done it, but at the same time I've tried to create something for myself."

Advertisement - Continue Reading Below

Advertisement - Continue Reading Below

text

**Notes:** Top-k sampling with k=50. Limits to top 50 most probable tokens.

---

