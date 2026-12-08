# Fraud-Dollar Policy Sweep

Selection rule: choose the alert-ranking policy on validation net savings only, then report one untouched final slice. Base review cost is $5.00 per false positive.

Best honest single policy across all budgets: `score_x_amount`.

Final `score_x_amount` metrics:

|budget|policy|alerts|precision_at_k|recall_at_k|f1_at_k|captured_amount_rate|captured_fraud_amount|false_positive_review_cost|net_savings|
|---|---|---|---|---|---|---|---|---|---|
|0.010000|score_x_amount|886|0.750564|0.215699|0.335097|0.411324|193161.023000|1105.000000|192056.023000|
|0.020000|score_x_amount|1772|0.656885|0.377554|0.479506|0.530669|249206.695000|3040.000000|246166.695000|
|0.030000|score_x_amount|2657|0.568310|0.489783|0.526132|0.628200|295008.124000|5735.000000|289273.124000|
|0.050000|score_x_amount|4429|0.439828|0.631852|0.518637|0.752483|353372.194000|12405.000000|340967.194000|
|0.100000|score_x_amount|8858|0.266426|0.765488|0.395277|0.876540|411630.701000|32490.000000|379140.701000|

Final `score_x_amount` versus plain score ranking:

|budget|policy|score_precision|policy_precision|score_recall|policy_recall|score_f1|policy_f1|score_amount_rate|policy_amount_rate|score_net_savings|policy_net_savings|net_savings_delta|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0.010000|score_x_amount|0.931151|0.750564|0.267596|0.215699|0.415722|0.335097|0.171695|0.411324|80324.287000|192056.023000|111731.736000|
|0.020000|score_x_amount|0.839165|0.656885|0.482322|0.377554|0.612564|0.479506|0.335552|0.530669|156152.893000|246166.695000|90013.802000|
|0.030000|score_x_amount|0.694769|0.568310|0.598767|0.489783|0.643206|0.526132|0.478881|0.628200|220831.510000|289273.124000|68441.614000|
|0.050000|score_x_amount|0.485663|0.439828|0.697697|0.631852|0.572684|0.518637|0.588710|0.752483|265073.292000|340967.194000|75893.902000|
|0.100000|score_x_amount|0.280650|0.266426|0.806357|0.765488|0.416381|0.395277|0.765620|0.876540|327681.763000|379140.701000|51458.938000|

Per-budget selected policies:

{
  "0.01": "score_x_amount",
  "0.02": "score_x_amount",
  "0.03": "cal_score_x_amount",
  "0.05": "score_x_amount",
  "0.1": "score_x_sqrt_amount"
}

Final per-budget selected-policy metrics:

|budget|policy|alerts|precision_at_k|recall_at_k|f1_at_k|captured_amount_rate|captured_fraud_amount|false_positive_review_cost|net_savings|
|---|---|---|---|---|---|---|---|---|---|
|0.010000|score_x_amount|886|0.750564|0.215699|0.335097|0.411324|193161.023000|1105.000000|192056.023000|
|0.020000|score_x_amount|1772|0.656885|0.377554|0.479506|0.530669|249206.695000|3040.000000|246166.695000|
|0.030000|cal_score_x_amount|2657|0.586376|0.505352|0.542857|0.606788|284953.006000|5495.000000|279458.006000|
|0.050000|score_x_amount|4429|0.439828|0.631852|0.518637|0.752483|353372.194000|12405.000000|340967.194000|
|0.100000|score_x_sqrt_amount|8858|0.279296|0.802465|0.414371|0.844831|396739.932000|31920.000000|364819.932000|

Final selected policy versus plain score ranking:

|budget|selected_policy|score_precision|selected_precision|score_recall|selected_recall|score_f1|selected_f1|score_amount_rate|selected_amount_rate|score_net_savings|selected_net_savings|net_savings_delta|
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0.010000|score_x_amount|0.931151|0.750564|0.267596|0.215699|0.415722|0.335097|0.171695|0.411324|80324.287000|192056.023000|111731.736000|
|0.020000|score_x_amount|0.839165|0.656885|0.482322|0.377554|0.612564|0.479506|0.335552|0.530669|156152.893000|246166.695000|90013.802000|
|0.030000|cal_score_x_amount|0.694769|0.586376|0.598767|0.505352|0.643206|0.542857|0.478881|0.606788|220831.510000|279458.006000|58626.496000|
|0.050000|score_x_amount|0.485663|0.439828|0.697697|0.631852|0.572684|0.518637|0.588710|0.752483|265073.292000|340967.194000|75893.902000|
|0.100000|score_x_sqrt_amount|0.280650|0.279296|0.806357|0.802465|0.416381|0.414371|0.765620|0.844831|327681.763000|364819.932000|37138.169000|

Key 3% check:

|policy|precision|recall|f1|captured_amount_rate|net_savings|
|---|---:|---:|---:|---:|---:|
|plain score|0.694769|0.598767|0.643206|0.478881|220831.510|
|score x amount|0.568310|0.489783|0.526132|0.628200|289273.124|
|selected|0.586376|0.505352|0.542857|0.606788|279458.006|

Diagnostic only: `final_label_oracle_diagnostic.csv` picks the best policy on final labels and is not deployable evidence.
