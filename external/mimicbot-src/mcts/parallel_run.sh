# This is just an example

# echo "Experiment 1: MnMs PUCT vs MimicBot"
# python parallel_evaluation.py \
#     --bot-p1 mnms \
#     --bot-p2 mimicbot \
#     --n-games 100 \
#     --time-move 10 \
#     --time-turn 120 \
#     --mnms-heuristic-p1 ball \
#     --model-p1 ../mimicbot/models/mimicbot_12mio.pt \
#     --model-p2 ../mimicbot/models/mimicbot_12mio.pt \
#     --random-p1 0.5 \
#     --mnms-use-puct-p1 \
#     --threads 1 \
#     --log test1 \
#     --debug
#########################################
echo "Experiment 2: all arguments"
    python parallel_evaluation.py \
    --bot-p1 mnms \
    --bot-p2 mnms \
    --n-games 100 \
    --time-move 5 \
    --time-turn 120 \
    --model-p1 ../competition/mimicbot_12mio.pt \
    --model-p2 ../competition/mimicbot_12mio.pt \
    --random-p1 0.5 \
    --random-p2 0.5 \
    --mnms-heuristic-p1 ball \
    --mnms-heuristic-p2 ball \
    --mnms-use-scripted-p1 \
    --mnms-use-scripted-p2 \
    --mnms-use-random-exploration-p1 \
    --mnms-use-random-exploration-p2 \
    --threads 1 \
    --log test2 \
    --debug
    