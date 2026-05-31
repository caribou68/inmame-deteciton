# Inmame Detection using Language Model
## Introduction
### What is Inmame
Inmame is an original character created by Shigeto Kawakita, who is a member of Shinku Jessica, from scratch.
Inmame says pretentious things and occasionally rhymes.
He hasn't been popular with women, but he's not self-deprecating.
In Shinku Jessica's Radio program, Shinku Jessica no Radio To-chan, there is a corner featured Inmame.
The corner asks listeners to send in things that Inmame might say. 
Kawakita will then determine whether it's Inmame or a fake Inmame.
### What is this repository
This project developes Inmame Detector.
This detector takes input that a Inmame might say and uses a language model to determine if it is Inmame.
## Prepare Dataset
Unfortunately, due to copyright issues, we cannot release the dataset publicly.
Please listen to Radio Dad, transcribe it, and create your own dataset.
This project accepts a CSV dataset with two columns, showing what Inmame might say and the correct label (1: Inmame, 0: not Inmame), as shown below:

```
text, label  
I've been holding my breath all day just to inhale the air you just exhaled, 1  
Did it hurt when you fell from heaven?, 0   
I was born to be bean, 0
...
```
Once you've created the dataset, place it in workspace/data.
## Install
1. Install Docker.
[https://docs.docker.com/desktop/]
2. Clone this repository.
3. Build the docker image
```
cd inmame-deteciton
docker build -t ws_inmame .
```
## Detection

1. Edit script
If you use Windows, change the path to the directory you want to mount.
```
docker run ^
-it ^
--rm ^
--name ws_inmame ^
-v "YOUR_PATH_TO_WORKSPACE"\ws_inmame/workspace:/workspace/ ^
ws_inmame:latest
```
If you use a different OS, it's convenient to create an equivalent script.

2. Run the container
```
.\run_container.bat
```
3. Run detection
```
python3 inmame_detection_bart.py
```
You can change the parameters from line 150 to line 153.
If you also want to tune the language model, comment out lines 113 and 114.
We use Japanese BART Model from Kyoto University (ku-nlp/bart-base-japanese)
