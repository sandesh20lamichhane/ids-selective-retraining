#!/bin/bash
cd /tmp/ids-selective-retraining; export PYTHONPATH=.; C=MyDrive/PhD_IDS_research/paper2_selective_retraining/results/70/checkpoints
mkdir -p /tmp/t70/intr/$C; cp -l /tmp/t70/base/$C/* /tmp/t70/intr/$C/; cd /tmp/t70/intr/$C
unlink A_unsw_nb15_full_0.pkl; unlink B_unsw_nb15_full_0.pkl; unlink C_unsw_nb15_full_0.pkl; unlink B_unsw_nb15_full_3.pkl; unlink C_unsw_nb15_full_3.pkl; unlink C_cse_cic_ids2018_2.pkl
unlink A_kitsune_1.pkl; unlink B_kitsune_1.pkl; unlink C_kitsune_1.pkl; unlink B_n_baiot_2.pkl; unlink C_n_baiot_2.pkl; unlink A_n_baiot_4.pkl; unlink B_n_baiot_4.pkl; unlink C_n_baiot_4.pkl; ls *.pkl | wc -l
#!/bin/bash
cd /tmp/ids-selective-retraining
for p in int:A:106,kill:B:107 int:B:109,kill:A:112 full; do echo "=== new process: $p"; python3 -W ignore /tmp/t70/run70.py /tmp/t70/intr $p; echo "exit $?"; done; echo ALLDONE
