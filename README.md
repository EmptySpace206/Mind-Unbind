This is the source for the game Mind Unbind. You may expand upon this game, or use concepts or code for other purposes. The core scoring engine is in MovePredictionEngine.py. 

The game can be downloaded from the Play Store at https://play.google.com/store/apps/details?id=com.minimalistapps.MindMove, or from the APK attached here. 

------------
Mind Unbind is an abstract, free-form drawing game. 
The goal is to draw a continuous curve, varying its directional flow, changing how it changes.

The obstacle? The player's own doodling habits, which make this an unexpectedly challenging game. 

The score indicates how the player's efforts at variation overcame repetitive tendencies. A score of 0 = parity with random, unintentional scribbling. 

Will your mindful changes perform better than mindlessness? 

------------
The game segments the continuous curve into a series of discrete 'moves' and scores the series by how much it varied over time. 

<img width="3251" height="4424" alt="ScoreIncrease1" src="https://github.com/user-attachments/assets/03f4764a-eecf-40c1-81e7-5b485ad7eddb" />

Scores range -100 to 100: from no variation (a straight line, or circle), to optimally contrasting shapes. A random, truly mindless scribbler - which has no intent to change, but also no habits of motion - averages 0.

Human scores span a narrower range, roughly -25 to +15. Effortful play typically reaches -25; yet surpassing +15 is rare, as subtle doodling defaults inevitably creep into our scribbling.

While you endeavor to vary curves as best you can, your signature habits lurk in the background, challenging your efforts. Even matching randomness can be quite difficult!

<img width="3243" height="2196" alt="ScoreIncrease2" src="https://github.com/user-attachments/assets/f3eba7a4-06e9-4d26-991b-c2c9ca0f5159" />
<img width="3243" height="2196" alt="ScoreIncrease3" src="https://github.com/user-attachments/assets/29dcb53c-dc06-42ca-8b07-c1bdedaac8f5" />

------------
Basic game loop of a 300 move game.
<img width="3294" height="2612" alt="GameLoop" src="https://github.com/user-attachments/assets/94e39a4f-ba21-4fbd-ad78-f0939c857669" />

The Shifting Seeds mode. Play a series of games, average the score. The first is seeded randomly, then each is seeded by the prior game -- either the most prominent pattern, or the most contrasting change. 
<img width="3294" height="2612" alt="GameSeries" src="https://github.com/user-attachments/assets/e1149bf8-bbff-4425-a518-d635602b9429" />





