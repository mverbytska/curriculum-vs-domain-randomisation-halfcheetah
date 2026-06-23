# Curriculum Learning vs Domain Randomisation for PPO Robustness
This repository provides source code for the paper *"Curriculum Learning and Domain Randomisation Strategies Comparison for Agent Robustness in the MuJoCo Environment"*, Mariia Verbytska, NaUKMA, 2026 

## Research question
  Which training strategy produces more robust PPO policies under variations of *dof_damping* in MuJoCo HalfCheetah: curriculum learning or flat domain randomisation?

## Strategies
  - **baseline:** fixed default damping throughout training
  - **curriculum_damping:** progressively expanding damping range (4 stages)
  - **flat_damping:** full damping range from step 0, no staging

## Scope
  We modify **only** the *dof_damping* parameter; everything else stays the same

## Stage durations
100k + 200k + 300k + 400k = 1M

## How to Run?
Clone the repo
```console
git clone https://github.com/mverbytska/curriculum-vs-domain-randomisation-halfcheetah 
```
In the command line specify the entry point to a whole flow: `main.py`
```console
python main.py
```
After that you can track the progress in the terminal and see the artefacts being generated and stored in your root directory of the project. 

## Results Reliability Disclosure
Inside **./original_paper_results** one can find both quantitative (.json) and qualitative (.png) results that served as the basis for all results and conclusions in the original paper. 
