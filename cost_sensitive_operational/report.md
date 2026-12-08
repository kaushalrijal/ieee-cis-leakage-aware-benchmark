# Cost-Sensitive Alert-Budget Optimization

Operational assumption: false-positive review cost is $5.00 per false positive. No final labels were used to choose policies.

Validation-selected policies:

{
  "0.01": "score_x_amount",
  "0.02": "score_x_amount",
  "0.03": "score_x_amount",
  "0.05": "score_x_amount"
}

Final one-shot metrics:

|budget|policy|alerts|precision_at_k|recall_at_k|f1_at_k|captured_amount_rate|captured_fraud_amount|false_positive_review_cost|net_savings|
|---|---|---|---|---|---|---|---|---|---|
|0.010000|score_x_amount|886|0.750564|0.215699|0.335097|0.411324|193161.023000|1105.000000|192056.023000|
|0.020000|score_x_amount|1772|0.656885|0.377554|0.479506|0.530669|249206.695000|3040.000000|246166.695000|
|0.030000|score_x_amount|2657|0.568310|0.489783|0.526132|0.628200|295008.124000|5735.000000|289273.124000|
|0.050000|score_x_amount|4429|0.439828|0.631852|0.518637|0.752483|353372.194000|12405.000000|340967.194000|

Final comparison against plain score ranking:

|budget|score_f1|selected_f1|score_amount_rate|selected_amount_rate|score_net_savings|selected_net_savings|net_savings_delta|
|---|---|---|---|---|---|---|---|
|0.010000|0.415722|0.335097|0.171695|0.411324|80324.287000|192056.023000|111731.736000|
|0.020000|0.612564|0.479506|0.335552|0.530669|156152.893000|246166.695000|90013.802000|
|0.030000|0.643206|0.526132|0.478881|0.628200|220831.510000|289273.124000|68441.614000|
|0.050000|0.572684|0.518637|0.588710|0.752483|265073.292000|340967.194000|75893.902000|

Benchmark comparison at 3% alert budget:

|metric|current benchmark|cost-sensitive selected|delta|
|---|---:|---:|---:|
|F1@3%|0.643200|0.526132|-0.117068|
|captured amount rate@3%|0.478900|0.628200|0.149300|

Leaky diagnostic: `final_oracle_leaky_diagnostic.csv` selects policies on final labels and is not deployable evidence.
