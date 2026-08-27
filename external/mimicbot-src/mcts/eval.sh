echo -------------------
echo MnMs-MC vs MimicBot
echo -------------------

python evaluation.py --bot-a mnms --bot-b mimicbot --model ../mimicbot/models/mimicbot_12mio.pt

echo -------------------
echo MnMs-MC vs MCTS
echo -------------------

python evaluation.py --bot-a mnms --bot-b mcts --model ../mimicbot/models/mimicbot_12mio.pt

echo -------------------
echo MnMs-MC vs MnMs-MC
echo -------------------

python evaluation.py --bot-a mnms --bot-b mnms --model ../mimicbot/models/mimicbot_12mio.pt
