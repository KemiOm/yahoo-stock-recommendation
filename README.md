# Stock Recommendation Program (hw2)

This program recommends buy, sell, or hold for a given stock ticker using a decision tree trained on historical performance versus the S&P 500 and fundamental features. The analysis is not one size fits all: explanations are tailored by sector, market cap, and ESG.

**Dependencies** are listed at the top of `hw2.py` (pandas, yahooquery, scikit-learn; optional yesg for ESG).

## What the program does

- invest(ticker, client=False)
  Returns (action, explanation) where:
  - action is buy, sell, or hold.
  - explanation is a short, qualitative justification. It varies by the company’s sector, size, growth/value profile, and ESG score.

- Sector- and size-aware analysis 
  Companies are evaluated in context:
  - Technology: growth, competitive position, earnings quality.
  - Financials: capital strength, dividend sustainability, interest-rate sensitivity.
  - Healthcare: pipeline, regulatory risk, pricing.
  - Consumer: demand resilience, margin stability.
  - Energy: commodity exposure, capex discipline, cash return.
  - Industrials: cyclicality, capital allocation.

  Larger vs. smaller caps and growth vs. value profiles are reflected in the wording. ESG scores are mentioned when available (strong / moderate / lower).

- Optional client type  
  The procedure can evaluate the stock for one portfolio type. client can be "income", "growth", or "esg" or False for a general recommendation. For income or growth the action is the same as the general model; the explanation is tailored to that context. For client="esg" the tree uses ESG proxy features (values flags, governance, leverage) and the explanation is framed only in terms of ESG portfolio fit.

## How it works 

### 1. Building the dataset: what is counted and what is factored
What gets counted the “answer” we train on
The program looks at dozens of stocks (50+), each from a fixed list of tickers that span technology, healthcare, financials, consumer, energy, and industrials. For each stock it does the following:

- It downloads about 10 years of daily adjusted closing prices from Yahoo Finance, adjusted so that dividends and stock splits don’t distort the numbers.
- It does the same for the S&P 500 index ticker ^GSPC, which is our stand‑in for “the market.”
- It finds the overlapping dates between that stock and the S&P 500 
- It computes total return over that period: price at last date ÷ price at first date − 1, for both the stock and the S&P 500.
- It then labels each stock using the difference between the stock’s return and the market’s return:
  - Good — the stock beat the market by more than a small band. We will later treat this as “buy.”
  - Bad — the stock lagged the market by more than that band. We treat this as “sell.”
  - Hold — the stock was within that band of the market. We treat this as “hold.”

So the “thing being counted” is: over the last ~10 years, did this stock clearly beat the market, clearly lag it, or sit in the middle? That label is what the model is trying to predict.

What gets factored in (the “inputs” for the model)
For each of those same stocks, the program also pulls a set of features from Yahoo Finance—things that might help explain why a stock was Good, Bad, or Hold:

- Numbers:
  - Beta — how much the stock tends to move with the market like 1.2 means it usually moves 20% more than the market
  - Dividend yield — how much the company pays out in dividends relative to the share price.  
  - ESG score — sustainability/risk score (Sustainalytics-style: lower = more sustainable). Fetched from Yahoo via yahooquery when available; if missing, the code optionally tries yesg pip install yesg. If no numeric score is available, the explanation uses sector/industry as an ESG proxy, so the explanation still tells a coherent story as with Yale-style divestment arguments without requiring a score.

- Categories (turned into buckets the tree can use):
  - Market cap bucket — large / mid / small / micro, based on the company’s total market value large = over $10B  
  - Growth vs value — derived from dividend yield low or no dividend → “growth,” meaningful dividend → “value,” in between → “blend” 
  - Sector — Technology, Financial Services, Healthcare, so we can explain differently for tech vs banks 
  - Latest earnings surprise — did the company beat, miss, or meet analysts' earnings estimate for the most recent quarter?
  - Risk leverage bucket (debt/equity: low / medium / high) — high leverage is used as an ESG proxy because research shows ESG ratings are associated with lower corporate leverage (see References).

All of this is stored in one table: one row per stock, with columns for return, label (Good/Bad/Hold), and every feature above. That table is the dataset. It is saved to a file `dataset_with_features.pkl` so that on the next run we can skip the long download step and just load that table.

---

### 2. How the decision tree works

A decision tree is a set of yes/no questions that you ask about a stock; each answer sends you down a branch until you reach a final answer: Good, Bad, or Hold.

- The program uses a tree with limited depth. That keeps the model simple and avoids memorizing individual stocks; we want broad patterns like “large-cap tech with low dividend tended to be Good”.
- The questions are about the features we collected: “Is sector = Technology?”, “Is beta &lt; 1.2?”, “Is dividend yield &lt; 0.01?”. The tree was trained on the dataset: it chose which questions to ask and in what order so that, on average, stocks that went to “Good” really had Good labels in the past, and similarly for Bad and Hold.
- Numeric features (beta, dividend yield, ESG score, values flags, governance percentages) are used as-is; missing values are filled with 0. Categorical features (sector, cap bucket, growth/value, earnings surprise, risk leverage bucket) are one-hot encoded so the tree can use “is this Technology? yes/no”, so the tree can split on “Technology vs not” or “value vs not,” etc.

So when you ask for a recommendation, the program is not re-running the last 10 years of returns. It is using the tree to say: “Given this stock’s current sector, cap, beta, dividend, earnings surprise, etc., the pattern we learned from the past says this stock looks more like the ones we labeled Good, Bad, or Hold.” The output is one of those three labels, which we then map to buy, sell, or hold. 

---

### 3. What happens on each run

When you run the main script:

1. Loading the dataset
   The program looks for the saved file `dataset_with_features.pkl` in the same folder as `hw2.py`.  
   - If the file exists: it loads that table into memory  . You’ll see a message like “Loaded dataset from cache: 90 rows.”  
   - If the file does not exist: it builds the dataset from scratch 
2. Training the tree 
   Using that table, the program trains one decision tree: it encodes all the features (numbers + categories), feeds them to the tree along with the Good/Bad/Hold labels, and the tree learns the yes/no rules. This trained tree is kept in memory for the rest of the run.

3. Printing a sample transcript
   The script prints a transcript of 5 randomly chosen companies from the dataset: 2 general recommendations (`invest(ticker)`), 1 for an income portfolio (`client='income'`), 1 for growth (`client='growth'`), and 1 for ESG (`client='esg'`).

If you call invest(ticker)

1. The program fetches current features for that ticker from Yahoo 
2. It encodes those features exactly like in training 
3. It runs the trained tree on that one row: the tree asks its yes/no questions and outputs Good, Bad, or Hold.
4. It maps that to buy, sell, or hold and builds the explanation using the sector/size-aware wording for technology we mention growth and earnings quality; for banks we mention capital and dividends and, ESG and earnings. No raw scores or stats are included—only that plain-language explanation.

So in short: count past performance vs the market (Good/Bad/Hold) and factor in sector, size, beta, dividend, earnings surprise, and ESG when available. The decision tree learns from that table and then, on each run, uses the same inputs to recommend buy/sell/hold and explain it in plain text.

## Transcript

When you run the script, it loads (or builds) the dataset, trains the tree, then prints a transcript of 5 random companies: 2 general, 1 income, 1 growth, 1 ESG. Example output (build messages may appear on first run):

```
Cache not found at .../dataset_with_features.pkl; building dataset (this may take a while)...
  Chunk 1/5 done, 20 rows so far
  Chunk 2/5 done, 40 rows so far
  Chunk 3/5 done, 60 rows so far
  Chunk 4/5 done, 79 rows so far
  Chunk 5/5 done, 90 rows so far
Dataset: 90 rows
Dataset with features: 90 rows (dropped 0 with missing features)
Saved dataset to cache: /Users/kemiomoniyi/Automated Decisions/Yahoo Finance/dataset_with_features.pkl

invest('INTC')
  -> buy
  Explanation: Our analysis suggests a buy. As a large-cap technology name with a growth profile, we weigh growth, competitive position, and earnings quality. Historically, names with similar sector, size, and profile have tended to outperform the market. Technology sector; governance and data-privacy practices are often in focus for responsible investors. The company is linked to immigration detention or surveillance; some investors consider social and human-rights criteria. Leverage (debt relative to equity) is high: the company carries substantial debt, which can mean higher financial risk and less resilience in downturns. Latest earnings beat expectations.

invest('CRWD')
  -> buy
  Explanation: Our analysis suggests a buy. As a large-cap technology name with a growth profile, we weigh growth, competitive position, and earnings quality. Historically, names with similar sector, size, and profile have tended to outperform the market. Technology sector; governance and data-privacy practices are often in focus for responsible investors. The company is linked to immigration detention or surveillance; some investors consider social and human-rights criteria. Leverage (debt relative to equity) is high: the company carries substantial debt, which can mean higher financial risk and less resilience in downturns. Latest earnings beat expectations.

invest('REGN', client='income')
  -> sell
  Explanation: Our analysis suggests a sell. As a large-cap healthcare name with a growth profile, we weigh pipeline, regulatory risk, and pricing. Historically, similar names have underperformed; we would reduce or avoid exposure. Technology sector; governance and data-privacy practices are often in focus for responsible investors. Leverage (debt relative to equity) is high: the company carries substantial debt, which can mean higher financial risk and less resilience in downturns. Latest earnings miss expectations.

invest('TMO', client='growth')
  -> buy
  Explanation: Our analysis suggests a buy. As a large-cap healthcare name with a growth profile, we weigh pipeline, regulatory risk, and pricing. Historically, names with similar sector, size, and profile have tended to outperform the market. Healthcare sector; access, pricing, and governance are common ESG themes. Leverage (debt relative to equity) is high: the company carries substantial debt, which can mean higher financial risk and less resilience in downturns. Latest earnings beat expectations.

invest('SNOW', client='esg')
  -> buy
  Explanation: For an ESG portfolio we recommend buy. Technology sector; governance and data-privacy practices are often in focus for responsible investors. Leverage (debt relative to equity) is high: the company carries a lot of debt compared to equity, which means higher financial risk and less resilience in downturns; many ESG frameworks treat high leverage as a governance and risk concern, so we would not add for an ESG portfolio. On balance, ESG and proxy criteria support inclusion in an ESG portfolio.



## References

- Do ESG ratings inhibit corporate leverage?, *Sustainability Accounting, Management and Policy Journal*, Vol. 16 No. 5, Emerald. https://www.emerald.com/sampj/article-abstract/16/5/1269/1256182/Do-ESG-ratings-inhibit-corporate-leverage

## Adding this project to GitHub

From the **Yahoo Finance** directory (this folder):

```bash
cd "Yahoo Finance"
git init
git add .
git commit -m "Stock recommendation program: decision tree, ESG proxies, invest(ticker, client)"
```

Create a new repository on GitHub (do **not** add a README or .gitignore there). Then:

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` and `YOUR_REPO_NAME` with your GitHub username and the repo name. `.gitignore` here excludes `venv/`, `*.pkl`, and `__pycache__/` so they are not pushed.
