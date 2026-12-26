"""35A: static audit of the 'Selectivity Buys Accuracy' draft.

Recomputes every number the draft states from the saved results in the
ids-drift-localization repository (data/processed/*.json, reports/tables/*.csv)
and writes one row per claim: draft value, value in the saved results, verdict.

Usage:  python 35a_static_audit.py <repo_root> <out_csv>
"""
import json, math, sys
from pathlib import Path
import pandas as pd

repo, out = Path(sys.argv[1]), Path(sys.argv[2])
P = repo / 'data' / 'processed'; T = repo / 'reports' / 'tables'
J = lambda n: json.load(open(P / n))
n18, n19, n21, n22 = J('phase5_18_triggered_retraining.json'), J('phase5_19_cost_latency.json'), J('phase5_21_hard_regime.json'), J('phase5_22_corrected_gate.json')
v1, v2, v3, n27 = J('phase7_26_benign_reference_trigger.json'), J('phase7_26_benign_reference_trigger_v2.json'), J('phase7_26_trigger_v3.json'), J('phase7_27_regime_confirm_v3.json')
r22 = pd.read_csv(T / '22_per_seed_raw.csv')
r27 = pd.DataFrame(n27['records'])
acc19 = {a['policy']: a for a in n19['accounting']}
pp18 = {a['policy']: a for a in n18['per_policy']}
rows = []
def add(cid, section, claim, draft, saved, verdict, note=''):
    rows.append(dict(id=cid, section=section, claim=claim, draft=draft, saved=saved, verdict=verdict, note=note))
rng = lambda s, d=3: f"{min(s):+.{d}f} to {max(s):+.{d}f}"

# --- regime benefit (Table 1, abstract, C1) ---
r22['benefit'] = r22.ceiling - r22.frozen
hard = r22[r22.breadth == 1].benefit; mild = r22[r22.breadth == 4].benefit
add('R1', 'Abstract, C1, 4.2', 'hard-regime benefit range', '+0.307 to +0.327', rng(hard), 'OK')
add('R2', 'Abstract, C1, 4.2, 6', 'mild-regime benefit range', '-0.117 to -0.120 (Sec 6: -0.121)', rng(mild),
    'MINOR', 'Sec 6 and Table 1 say -0.121 for one seed; saved value rounds to -0.120')
draft_t1 = {(42,1):.328,(42,2):.242,(42,4):-.119,(7,1):.312,(7,2):.244,(7,4):-.117,(123,1):.307,(123,2):.235,(123,4):-.121,(2024,1):.316,(2024,2):.257,(2024,4):-.120}
bad = [f"s{s} b{b}: draft {d:+.3f} saved {r22[(r22.seed==s)&(r22.breadth==b)].benefit.iloc[0]:+.3f}"
       for (s,b), d in draft_t1.items() if abs(round(r22[(r22.seed==s)&(r22.breadth==b)].benefit.iloc[0],3)-d) > 0.0005]
add('R3', 'Table 1', 'per-cell benefit values', '12 cells', f'{12-len(bad)}/12 match', 'MINOR' if bad else 'OK', '; '.join(bad))
fa = int(r22.fa_k.sum()); fn = int(r22.fa_n.sum())
add('R4', 'Abstract, Table 1', 'legacy pooled quiet false fires', '23/120 = 19.2%', f'{fa}/{fn} = {fa/fn:.1%}', 'OK',
    'but the 3 breadths of one seed share the same quiet rows (build_regime shuffles benign rows first, independent of breadth): 4 distinct quiet streams, not 12')

# --- CICIDS catastrophic regime (4.1, abstract) ---
t250, t2500, sl = acc19['triggered_250'], acc19['triggered_2500'], acc19['always_sliding']
add('C1', 'Abstract, 4.1', 'triggered-2,500 recall on CICIDS', '0.913', f"t2500 {t2500['recall']:.3f}; t250 {t250['recall']:.3f}", 'WRONG',
    '0.913 is the 250-label policy; the 2,500-label policy gives 0.916')
add('C2', '4.1', "'oracle' recall on CICIDS", '0.909 (oracle)', f"always_sliding {sl['recall']:.3f}; cumulative oracle (nb18, per-window mean) {pp18['cumulative']['mean_recall']:.3f}", 'WRONG',
    '0.909 is full-label sliding, not the oracle')
add('C3', 'Abstract, 4.1', 'recovery of frozen-to-oracle gap', '98.8%', f"{pp18['triggered_250']['recovery_fraction']:.1%} (nb18, triggered-250, per-window mean recall 0.836 vs oracle 0.846)", 'WRONG',
    '98.8% comes from nb18 and the 250-label policy, with a different recall average; it cannot be paired with 0.913')
add('C4', 'Abstract, 4.1', 'label cost fraction', '0.48%', f"{t250['label_cost']:,}/{sl['label_cost']:,} = {t250['label_cost']/sl['label_cost']:.2%} (250-label policy vs sliding); 2,500-label policy {t2500['label_cost']/sl['label_cost']:.2%}", 'MISATTRIBUTED',
    '0.48% is the 250-label policy against sliding, not against an oracle; the 2,500-label policy costs 4.8%')
add('C5', '4.1', 'false positives of triggered policy', 'sub-one-percent FPR', f"t250 FPR {t250['fpr']:.4f} ({t250['alert_volume_fp']:,} FP); t2500 {t2500['fpr']:.4f} ({t2500['alert_volume_fp']:,}); sliding {sl['fpr']:.4f} ({sl['alert_volume_fp']:,})", 'INCOMPLETE',
    'true, but the triggered policies raise 3.4 to 4.1 times the false positives of sliding; must be reported')
nt = n18['gates']['n_triggers_largest_budget']
add('C6', '4.1, 1', 'the CICIDS trigger is selective', 'KS-triggered selective policy', f"fired {nt} of {n18['n_windows']-1} retrain opportunities; nb18 selectivity gate g2_selective = {n18['gates']['g2_selective']}", 'WRONG',
    'on CICIDS every window is drift and the trigger fired on almost every window, so this policy is cumulative 250-label retraining, not selective retraining')

# --- trigger hardening (5.x, Table 2) ---
w = 1.959964**2; wil = w / (10 + w)
add('H1', '5.1', 'Wilson upper bound at 0/10', '0.277', f'{wil:.3f}', 'OK')
b1v2 = v2['per_breadth'][0]['treatment']
add('H2', '5.2', 'iteration-two quiet false fires', '2/8 at every breadth; 1.6 expected', ', '.join(f"b{p['breadth']}: {p['treatment']['fa_k']}/{p['treatment']['fa_n']}" for p in v2['per_breadth']) + f"; 8/5 = {8/5}", 'OK')
t2 = []
draft_t2 = {1: (0.0155, 0.0173, 0.868, 0.966), 2: (0.0147, 0.0187, 0.914, 0.956), 4: (0.0128, 0.0175, 0.842, 0.987)}
for p in v3['per_breadth']:
    c, t = p['control'], p['treatment']; d = draft_t2[p['breadth']]
    sv = (round(c['tau'],4), round(t['tau'],4), round(c['recall_t2500'],3), round(t['recall_t2500'],3))
    if any(abs(a-b) > 0.00051 for a, b in zip(sv, d)): t2.append(f"b{p['breadth']} saved {sv} draft {d}")
add('H3', 'Table 2', 'legacy vs hardened tau and recall', 'Table 2', f'{3-len(t2)}/3 rows match', 'MINOR' if t2 else 'OK', '; '.join(t2))
gain = [p['treatment']['recall_t2500'] - p['control']['recall_t2500'] for p in v3['per_breadth']]
add('H4', '5.3', 'hardened minus legacy recall at seed 42', '+0.10 to +0.145', rng(gain), 'WRONG', 'breadth 2 gains only +0.042')
nf = {p['breadth']: len(p['treatment']['triggers']) for p in v3['per_breadth']}
add('H5', '5.2, 6, 7.1', 'mechanism: accumulating label pool retains memory', 'pool accumulates across fires', f"hardened trigger fired {nf} times per breadth at seed 42; nb27 labels_250 = 250 (one fire) in {int((r27.labels_250==250).sum())}/12 streams", 'UNSUPPORTED',
    'with one fire the pool is a single 2,500-row sample of the first drift window; there is no accumulation, so the memory explanation does not apply; sliding loses for another reason (to test in nb35: its first drift window is predicted by a model trained on a benign-only quiet window)')
add('H6', '5.3, 6', 'latency exactly one window', '1 everywhere', f"latencies {sorted(set(r27.latency))}", 'OK (by construction)',
    'K=2 persistence makes latency 1 the minimum possible on a strong drift; not an independent finding')

# --- regime under hardened trigger (6, Table 3, abstract) ---
add('S1', 'Abstract, 6', 'pooled quiet fires, hardened', '0 of 12 streams (72 windows)', f"{int(r27.fires_quiet.sum())} fires over {int(r27.n_quiet.sum())} monitored windows", 'OK',
    'but only 4 distinct quiet streams (24 distinct windows): one-sided 95% upper bound on the per-window false-fire rate 1-0.05^(1/24) = 11.7%')
w2500 = int((r27.cheap > r27.ceiling).sum()); w250 = int((r27.cheap250 > r27.ceiling).sum())
add('S2', 'Abstract, C3, 6', 'budgeted policy beats sliding in 12/12 cells', '12/12 with 250-500 labels', f"2,500-label: {w2500}/12; 250-label: {w250}/12", 'OK (count) / MISATTRIBUTED (labels)',
    'the recall values quoted are the 2,500-label policy, whose cost is 10x labels_250 = 2,500 to 5,000 labels; P-A6-3a (12/12) in the notebook compares against the legacy trigger, not sliding')
b4 = r27[r27.breadth == 4]
lose = int((b4.cheap250 < b4.frozen).sum()); lose25 = int((b4.cheap < b4.frozen).sum())
add('S3', 'Abstract, 6', 'mild regime: selective policy preserves the frozen model', '0.988 vs frozen 0.982 (seed 2024)', f"2,500-label beats frozen in {4-lose25}/4 (margins {rng(b4.cheap-b4.frozen,4)}); 250-label loses to frozen in {lose}/4 ({rng(b4.cheap250-b4.frozen)})", 'WRONG',
    'the trigger fired (labels_250 = 250) in every mild stream, so it did not decline to adapt; it replaced the frozen model with a model trained only on the new labels')
h = r27[r27.breadth == 1]
add('S4', '6, Table 3', 'hardest regime hardened vs sliding', '0.966-0.971 vs 0.958', f"{h.cheap.min():.3f}-{h.cheap.max():.3f} vs {h.ceiling.min():.3f}-{h.ceiling.max():.3f}", 'OK (2,500-label policy)')
g = pd.read_csv(T / '27_gap_closing_v3.csv')
add('S5', '6, Table 3', 'gap-closed fraction', '1.07-1.54', f"{g.gap_closed_frac.min()}-{g.gap_closed_frac.max()}", 'OK')
d = r27.cheap.values - r22.sort_values(['seed','breadth']).set_index(['seed','breadth']).loc[list(zip(r27.seed, r27.breadth))].cheap.values
add('S6', '6', 'hardened beats legacy in 12/12, +0.034 to +0.187', '12/12', f"{int((d>0).sum())}/12, {rng(d)}", 'OK')
fpr21 = {p['breadth']: p['fpr'] for p in n21['per_regime']}
add('S7', 'whole paper', 'false-positive rates of the regime policies', 'not reported (recall only)', f"seed 42, legacy run: breadth 1 FPR frozen {fpr21[1]['never']:.3f}, sliding {fpr21[1]['always_sliding']:.3f}, t2500 {fpr21[1]['triggered_2500']:.3f}; breadth 4 frozen {fpr21[4]['never']:.3f}, sliding {fpr21[4]['always_sliding']:.3f}", 'MISSING',
    'at breadth 4 the frozen detector flags 17.7% of benign flows versus 2.3% for sliding, so "retraining destroys accuracy in the mild regime" is a recall/false-positive trade-off; nb27 did not save FPR at all')

# --- design and provenance ---
add('D1', '2, 3.1', 'streams are day-ordered replays', 'day- or family-ordered real traffic', 'UNSW streams: rows drawn at random (build_regime shuffles benign and novel rows); only CICIDS is day-ordered', 'WRONG',
    'UNSW drift is an abrupt switch to an i.i.d. mixture of novel families, not temporal drift')
add('D2', 'Abstract, 3.1', 'every gate and prediction pre-registered (verifiable)', 'pre-registered', 'PREREG addenda A3-A6 have blank date and commit fields; the first repository commit (f7a316c, 2026-08-08) is after the runs (2026-06-12 to 2026-07-09)', 'NOT VERIFIABLE',
    'say "planned before each run, per the decision log" or drop the claim; new experiments must be pre-registered by commit hash')
add('D3', '5, 6', 'hardened trigger confirmed on fresh data', 'fresh pre-registration', 'trigger v1-v3 were designed on seed 42 streams (nb26); nb27 reuses seed 42', 'CAVEAT',
    'only seeds 7, 123, 2024 are held out; and all seeds draw from the same UNSW pool')
add('D4', '3.1', 'four seeds are independent replications', '4 seeds', f"sliding recall at breadth 1 across seeds: {rng(h.ceiling,4)}", 'CAVEAT',
    'seeds reshuffle the same UNSW rows and reseed the forest; they measure run-to-run noise, not generalization')
pd.DataFrame(rows).to_csv(out, index=False)
print(pd.DataFrame(rows)[['id','verdict','claim']].to_string(index=False))
