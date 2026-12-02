# BTP presentation script

**Total time:** the spoken text is about 5,200 words, which is about 40 minutes at a calm pace (130 words per minute). With pauses, pointing at figures and changing slides, expect 45–50 minutes, which leaves about 10 minutes for questions in a one-hour slot.

**Audience:** Prof. Dileep knows the area. Gopal sir works in a different field. Whenever a technical term appears for the first time, the script explains it in one plain sentence. Say those sentences even if it feels slow; they are for the co-mentor, and they cost only a few seconds each.

**Slide numbers** below are the numbers shown in the bottom-right corner of each slide. Section-divider slides (the plain "Phase …" slides) have no number. On those, you only say one transition sentence.

**Timing plan**

| Part | Slides | Minutes |
|---|---|---|
| Opening | title, 1, 2 | 4 |
| Phase 1: Groundwork | 3–5 | 6 |
| Phase 2: Models on 2019 PA | 6–7 | 5 |
| Phase 3: Cross-corpus check | 8–12 | 9 |
| Phase 4: Real training replays | 13–17 | 9 |
| Phase 5a: Random loudspeaker simulation | 18–23 | 9 |
| Phase 5b: Complete system | 24–27 | 6 |
| Summary | 28–31 | 4 |
| **Total** | | **52** |

If you are running late, shorten slides 9, 12, 22 and 27. Their key sentence is marked **[short version]**.

---

## Opening (about 4 minutes)

### Title slide

> Good morning. My project is on replay attack detection for speaker verification. The title is "What Replay Detectors Really Learn", and the short answer, which I will build up to, is that they mostly learn the sound of the loudspeakers in their training data.
>
> I will go through the project in the order it happened, from the literature survey in August to the paper at the end. For each phase, I show the main result and how it decided the next step.

### Slide 1: The problem: replay attacks

> First, the problem. A speaker verification system, which I will call ASV, is a system that checks whether a voice belongs to the person it claims to be. It is used, for example, in phone banking or voice assistants.
>
> The top row of the diagram is the normal case: a person speaks, and the ASV system hears them directly.
>
> The bottom row is a replay attack. The attacker records the person, for example on a phone, and later plays that recording through a loudspeaker to the ASV system. The ASV system hears the correct voice, because it really is that person's voice, so it accepts it.
>
> This attack needs no technical skill: just a phone and a loudspeaker. That makes it the most practical attack on speaker verification.
>
> To stop it, we add a second system called a replay detector, also called a countermeasure, or CM. Its job is not to recognise the speaker. Its job is to notice that the sound went through an extra loudspeaker, an extra room and an extra microphone.
>
> The known problem in this field is that replay detectors trained on one dataset often fail on recordings from devices they have not seen. This project asks why, by looking at what the detectors actually learn from their training replays.

### Slide 2: How the project went

> This is the timeline. There are five phases, from August to November.
>
> The project started with a model design, "layer-aware fusion of WavLM and CQT features", which I will explain shortly. It ended somewhere quite different: with an analysis of what replay detectors learn from their training data, and a method to simulate that.
>
> The change of direction was not planned. At each phase, the results decided what the next step should be, and I will show those results one by one.

---

## Phase 1: Groundwork (about 6 minutes)

### Divider: Phase 1

> The first phase was groundwork: the literature, the datasets and a first baseline.

### Slide 3: What a replay does to the signal

> Before building any detector, I needed to understand what a replay physically changes in the sound.
>
> A genuine recording reaches the ASV microphone through one path: the person's voice, the room, and the microphone. A replay has extra steps. The voice is first recorded by the attacker's microphone, then played through a loudspeaker, then travels through a second room, and is picked up by a second microphone.
>
> The equation writes this in the frequency domain. For the co-mentor: any sound can be split into its frequencies, from low bass to high treble, and the frequency domain describes how much energy the sound has at each frequency. Each device in the chain multiplies that by its own "frequency response", which is how strongly it passes each frequency. The term in the middle, H-spk, is the loudspeaker.
>
> The literature lists three kinds of replay cues. First, the loudspeaker changes the balance of frequencies. Small loudspeakers cannot produce bass, and they have peaks and dips in between. In audio this is called "colouring", and it is the word in our title. Second, the loudspeaker adds distortion. Third, the second room adds echo and noise.
>
> The figure on the right is one phrase from the 2017 dataset, genuine on the left and replayed on the right. You can see the replay has less energy at high frequencies and a boost at the very low end. So the replay does leave a mark on the signal. The question is which of these marks a detector actually uses.

### Slide 4: Datasets

> These are the datasets. For the co-mentor: in machine learning, each dataset is split into a training set, which the model learns from; a development set, or Dev, which we use to choose settings; and an evaluation set, or Eval, which is only used for the final test.
>
> ASVspoof is the standard challenge series in this field.
>
> - ASVspoof 2019 PA is the most common training set. Its replays are simulated in software, not recorded.
> - ASVspoof 2017 V2 contains real replays, recorded with real loudspeakers and microphones. It is my main test set.
> - ReMASC is another real replay dataset, recorded with voice-assistant microphones. It becomes important in phase 4.
> - ASVspoof 2021 PA and ReplayDF are two more test sets I added later. ReplayDF is used as a fully blind test.
>
> One thing I found in the August audit: in 2017 V2, every training replay was recorded with one single recorder and only three playback devices, while the evaluation set has 23 playback devices, most of them never seen in training. So a model can learn the training devices rather than replay in general. This idea comes back throughout the project.

### Slide 5: First baseline: CQCC-GMM

> The first thing I built was the official ASVspoof baseline, called CQCC-GMM, implemented from scratch.
>
> CQCC are hand-designed features. For each short frame of audio, they take the spectrum and compress its overall shape into 20 numbers, plus how those numbers change over time. GMM, a Gaussian mixture model, is a simple statistical model. We fit one GMM to genuine speech and one to replays. For a new recording, we ask which of the two models explains it better.
>
> Now the metric, which I will use on every slide: EER, the equal error rate. A detector gives each recording a score, and we pick a threshold. Two errors can happen: a replay gets accepted, or a genuine recording gets rejected. EER is the error rate at the threshold where these two are equal. Lower is better. 0% is perfect, and 50% is no better than a coin toss.
>
> My implementation gets 7.6% on Dev and 11.8% on Eval, close to the published 9.1% and 13.7%. This is not a contribution. It is a check that my feature extraction, scoring and EER code were correct before building anything more complex.

---

## Phase 2: Models on 2019 PA (about 5 minutes)

### Divider: Phase 2

> In the second phase, I moved to ASVspoof 2019 PA, which is the standard training set for replay detection, and built deep learning models.

### Slide 6: LCNN baseline and WavLM layer probes

> First, a deep learning baseline: the LCNN, a light convolutional neural network. It looks at the spectrogram of the audio, which is basically an image of frequency against time, the way an image classifier looks at a photo. It reaches 5.45% EER on 2019 PA Dev.
>
> Second, WavLM. WavLM is a large model from Microsoft, trained on about 94,000 hours of speech without any labels. It turns raw audio into a sequence of feature vectors, through 13 stages that we call layers. The early layers stay close to the raw sound. The later layers describe more of what is being said.
>
> My hypothesis was that replay information, which is about the recording channel and not the words, should be in the early layers. To test this, I took each layer separately and trained the simplest possible classifier on it, a single linear layer. This is called a "probe". If even a linear classifier can separate genuine from replay using a layer, then that layer contains the information.
>
> The plot shows the result: the error is lowest in the early layers, 15.3% at layer 1, and rises to 21.4% at the last layer. So replay cues are strongest in the early layers, and the deep layers throw them away. That supported the idea of using early WavLM layers.

### Slide 7: Fusing CQT and WavLM

> The original project idea was to combine both: the spectrogram branch of the LCNN and the early WavLM layers. I built three ways of combining them. Concatenation simply joins the two feature vectors. Gated fusion learns, for each recording, how much to trust each branch. Cross-attention lets the WavLM features look at specific regions of the spectrogram.
>
> All three beat both single models on 2019 PA. The best, concatenation, reached 4.59%, against 5.45% for the LCNN alone and 15.3% for the WavLM probe. At this point, the original plan looked like it was working. But this is all on 2019 PA, and the next question was whether it holds on real recordings.

---

## Phase 3: The cross-corpus check (about 9 minutes)

### Divider: Phase 3

> Phase three was the cross-corpus check: testing these models on real recordings from a different dataset.

### Slide 8: Testing on real recordings

> I took the models trained on 2019 PA and tested them on 2017 V2, which has real replays. No 2017 data was used for training or tuning.
>
> The result: every model loses about 40 percentage points. The LCNN goes from 5.45% to 50%, which is chance level. The fusion models are at 44 to 46%.
>
> So the ranking on 2019 PA says nothing about real replays. A model that looks best on simulated data can be at chance on real data. That raised two possibilities: either 2019 PA contains shortcuts that the models exploit, or the models themselves are the problem. The next slides check both.

### Slide 9: Shortcut 1: padding encodes the clip length

> For the co-mentor: a "shortcut" is a cue that separates the classes in the training data but has nothing to do with the real task, so it does not work on new data.
>
> The first shortcut was in my own preprocessing. The spectrogram is scaled so that its loudest point is 0 decibels. Short recordings were filled up to a fixed length with zeros, and in this scale zero means "as loud as the loudest point". So the padding showed up as a bright block whose width told the model how long the recording was.
>
> In 2019 PA, recording length is related to the label. Using only the length, you already get 40.7% EER. That is bad, but better than chance, so it is usable. In 2017 V2, length gives 47.7%, which is close to chance.
>
> I fixed it by repeating the recording instead of filling with zeros. The fusion models improved a little on 2017, and the LCNN's honest in-domain error went up from 5.45 to 6.61%, so part of the earlier result came from this shortcut. But the LCNN stayed at chance on 2017.
>
> The box at the bottom asks whether the spectrogram branch helps at all on real recordings. I mixed the scores of a WavLM-only model and the LCNN with a weight. On 2017, any weight on the LCNN made things worse: WavLM alone gave 32.9%, and every mix was worse. So the spectrogram branch carried nothing that transfers, and the fusion models were leaning on it because it is so strong on 2019 PA. A plain WavLM model beat every fusion on real replays. That ended the fusion direction.
>
> **[short version]** Zero-padding showed the model the recording length, which separates the classes only in 2019 PA. Fixing it helped a little. Mixing scores showed the spectrogram branch adds nothing on real data, so I dropped it.

### Slide 10: A better back-end: ECAPA-TDNN on early WavLM layers

> Next, a better model for the WavLM features. The probe from before averaged each layer over the whole recording, which throws away how the sound changes over time.
>
> ECAPA-TDNN is a model originally designed for speaker verification. It reads the sequence of features frame by frame, learns which features and which moments in the recording matter, and summarises the whole recording into one vector of 192 numbers. A final layer then decides genuine or replay.
>
> I fed it WavLM layers 0 to 4, combined with learned weights. It halved the error of the earlier WavLM model, to 4.85%, without any spectrogram input. When I gave it all 13 layers, it put 68% of its weight on layers 0 to 4 by itself, which again confirms that the early layers matter. This model, ECAPA on WavLM layers 0 to 4, is the main model for the rest of the project.
>
> But notice the last column: on 2017 it is still at 33 to 38% whatever layers I use. A better model on 2019 PA did not fix the real-data problem.

### Slide 11: Shortcut 2: trailing silence

> The second shortcut is in the 2019 PA data itself. About 40% of each 2019 PA recording is silence, and the replays have more silence at the end than the genuine ones. Using only the length of the trailing silence gives 35% EER. 2017 recordings have almost no silence at all.
>
> When I trimmed the silence from every recording, the error on 2019 PA more than doubled, from 4.85 to 12.4%, while 2017 did not change at all. So most of the in-domain accuracy came from the silence, and none of it transferred. This was also noted in earlier work, so it is a confirmation, not a new discovery.
>
> From here on, every recording in every experiment is trimmed.

### Slide 12: Changes to the model and training do not close the gap

> With the shortcuts removed, I tried three more ideas, some of them suggested in our meetings.
>
> First, bi-resolution with WSSL, from a thesis on language identification. It processes the audio at two time resolutions and adds a loss that removes whatever the two views share. In language identification, the shared part is the speaker and the microphone, which is noise for that task. In replay detection, the shared part is exactly the replay channel. So it removed the cue we need, and the error went to 56%, worse than chance. Without that loss, two resolutions did not help either.
>
> Second, gradient reversal, a domain adaptation method. It trains the model so that its features cannot tell which of the 27 simulated rooms a recording came from. It did remove the room information, but 2017 did not improve. So the simulated rooms are not the cause.
>
> Third, the mean teacher, which uses unlabelled 2017 recordings. The model is trained to give consistent answers on slightly changed versions of the 2017 audio, guided by an averaged copy of itself. On average it improved by 4 points, but across runs it ranged from 20% to 39%, and the gain was not statistically significant.
>
> The conclusion of this phase was that the problem is not in the model. It is in the training data.
>
> **[short version]** Three more methods: a multi-resolution loss, which removed the replay cue itself; gradient reversal, which removed room information without helping; and the mean teacher, which was unstable and not significant. So the problem is the training data, not the model.

---

## Phase 4: Training on real replays (about 9 minutes)

### Divider: Phase 4

> So in phase four, I changed the training data: instead of simulated replays, I trained on recorded ones.

### Slide 13: Real replays: 2017 V2 train and ReMASC

> First, I trained on 2017 V2's own training set. It helped on 2017, from 34% down to 21.5%. But it did not help on ReMASC, at 37.6%. That training set has only three playback devices, so the model learns those devices.
>
> Then I trained on ReMASC, which has more devices, recorders and environments. I use one microphone channel from each recording, about 40,000 clips.
>
> Trained on ReMASC, without any 2017 data at all, the model reaches 15.2% on 2017. That is better than training on 2017's own training set, by 6.4 points, and the difference is significant. Even ReMASC cut down to the same size as 2017's training set gives 16.2%.
>
> For the co-mentor: "significant" here means we checked, with a statistical test, that the difference is unlikely to be a random effect of which test recordings we happened to have. And every result is the average of three to five training runs with different random starting points, called seeds.

### Slide 14: Does this hold for other models?

> A natural question is whether this is specific to my model. So I trained three other well-known detectors on exactly the same data: AASIST, the LCNN and the CQCC-GMM. I tested all of them on four test sets.
>
> The pattern: the two models that work on the raw audio waveform, ECAPA with WavLM and AASIST, transfer from ReMASC to 2017. The two models that use a fixed spectrogram, the LCNN and the GMM, do not. They learn ReMASC itself well, but they don't carry it over to 2017.
>
> So the effect of the training data is real, but how much it helps depends on the model. That is why my later conclusions are stated for the WavLM-based model.

### Slide 15: Which diversity matters?

> ReMASC differs from 2017's training set in three ways: more playback devices, more recorders and more environments. To find out which one matters, I trained on subsets of ReMASC that vary only one factor at a time, with the same amount of data in every subset. Every subset was trained three times. In total that is 135 training runs.
>
> The plot shows the error on 2017 against how many devices, recorders or environments are kept. The table shows the playback devices.
>
> The answer is clear: it is about which playback devices are in training, not how many. The headphones alone, the iPod alone, and both together all fail, at 36 to 48%. Every subset that contains one of the two Sony portable loudspeakers transfers. The Sony SRS-X5 alone gets 18.6%, close to all four devices together at 16.5%.
>
> To put a number on it: across the 45 playback runs, whether a Sony loudspeaker is in training explains 80% of the variation in the error, while the number of devices explains only 33%. Recorders and environments matter much less.

### Slide 16: Each training device catches its own kind of replay

> To see why, I split 2017's 23 playback devices into five groups: studio monitors, cheap PC speakers, the built-in speakers of laptops, tablets and phones, headphones, and line output, which means a cable plugged straight in with no loudspeaker at all. The device names come from the dataset's documentation, and the grouping is mine.
>
> Each cell is the error on one group's replays. Low means the detector catches that group.
>
> The iPod-trained detector catches the built-in laptop, tablet and phone speakers very well, at 9.6%, which makes sense because the iPod is itself a small built-in speaker. But it fails on everything else. The Sony detectors do the opposite: they catch monitors and PC speakers. And 2017's evaluation set is mostly monitors and PC speakers, which is why the Sony devices transfer best overall.
>
> No detector catches the line-output replays, which have no loudspeaker, and the headphone replays are also hard.
>
> So a detector does not learn "replay" in general. It learns to catch replays from the kind of loudspeaker it was trained on.

### Slide 17: Why does 2019 PA fail? Its near-flat replays

> This leads back to 2019 PA. 2019 PA simulates its loudspeakers in three quality classes. The best class, called perfect quality, is an ideal loudspeaker with a completely flat frequency response. That means it does not change the sound at all. It has no colouring.
>
> When I trained only on these perfect-quality replays, the detector failed on 2017 just as badly as with all of 2019 PA: 34.8%. When I trained on the high- or low-quality classes, which do colour the sound, the error dropped to 22 to 23%.
>
> So a large part of 2019 PA's failure comes from replays that have no loudspeaker colouring to learn from.
>
> Putting all of this together gives the hypothesis in the box. A replay detector learns the playback-device colouring of its training replays. If that is true, two things should follow. Simulated colouring, created from genuine speech alone, should work. And the shape of that colouring should matter, not just how strong it is. Phase five tests exactly that.

---

## Phase 5a: Random loudspeaker simulation (about 9 minutes)

### Divider: Phase 5a

> The fifth phase is the main method of the project: random loudspeaker simulation, or RLS.

### Slide 18: Random loudspeaker simulation (RLS)

> The idea is simple. If detectors learn loudspeaker colouring, we can create training replays by passing genuine speech through simulated loudspeakers. And instead of a few fixed loudspeakers, we generate a new random loudspeaker for every single clip.
>
> The diagram shows the steps. First, a small distortion, the non-linearity. Then the main part, the linear response: a random bass cut-off, a random treble cut-off and two to five random peaks and dips. This is the colouring. Optionally, a simulated second room and microphone. Finally, the clip is scaled back to its original loudness.
>
> This needs no replay recordings at all. Here I used only the 5,400 genuine clips of 2019 PA.
>
> Two details are important. First, the simulated room and microphone are also applied to half of the genuine clips. Otherwise the model could learn "room means replay", which would be a new shortcut. Second, every clip keeps its original loudness, so loudness cannot be a shortcut either. All the random ranges were fixed once, before seeing any results.

### Slide 19: Simulated vs. real loudspeaker responses

> This plot shows what the simulated loudspeakers look like. Each curve is a frequency response: how much a device boosts or cuts each frequency, from low on the left to high on the right.
>
> The grey curves are 50 random RLS loudspeakers. Most of them drop steeply on the left, which is the bass roll-off of a small loudspeaker, and wobble in the middle.
>
> The coloured curves are the real ReMASC devices, which I estimated from the data by comparing replayed and genuine recordings. Two things stand out. None of the ReMASC devices has the bass roll-off that the simulated ones have. And the headphones and iPod rise at high frequencies, which RLS never produces. Keep this in mind: it will explain where RLS falls short.

### Slide 20: RLS matches real replays on 2017 V2

> The main result. Same model, same training setup, only the training replays change.
>
> With 2019 PA's simulated replays, the error on 2017 is 35%. With real ReMASC replays, 15.2%. With RLS, made only from genuine speech, 14.2%. The difference between RLS and real ReMASC replays is not significant, so simulated loudspeakers are as good as real ones here. RLS is also significantly better than training on 2017's own training set at the same amount of training.
>
> RLS also beats the best of 2019 PA's quality classes by 8 points, without needing quality labels. And it helps the other detectors too: the LCNN improves by 13 points on 2021 PA.

### Slide 21: What in the simulation does the work?

> Next, which part of the simulation does the work? I trained with each part on its own.
>
> The room and microphone alone, without a loudspeaker, is no better than 2019 PA. The distortion alone is useless. The linear response alone, which is the colouring, is almost as good as the full simulation. So the colouring is what matters.
>
> Then the key control, which tests the second prediction of the hypothesis. I replaced the loudspeaker-shaped response with a random smooth curve that changes the sound by exactly the same amount, but does not look like a loudspeaker. It was 16 points worse, and this is significant. We fixed the criterion for this test before running it.
>
> So, on 2017, it is not just about changing the sound. The shape of a loudspeaker matters.

### Slide 22: Ranges and number of loudspeakers

> Two more checks. On the left, I restricted the random loudspeakers to only small ones or only large ones. The small ones catch the built-in speakers very well, but miss the studio monitors. The large ones do the opposite. This is the same split we saw with the real devices on slide 16. Only the full range covers both.
>
> On the right: instead of a new loudspeaker per clip, I used a fixed set of K loudspeakers. With one loudspeaker, the error is 36%. It falls steadily as K grows, to 15% at 256. A new loudspeaker for every clip is best. So variety of loudspeakers is what makes it work.
>
> Also, halving or doubling the random ranges changes the result by less than one point in most cases, so the result is not tuned to the specific ranges.
>
> **[short version]** Small and large loudspeakers each catch their own device types, like the real devices. More distinct loudspeakers give lower error, from 36% with one to 15% with 256. And the result is not sensitive to the exact ranges.

### Slide 23: Where RLS falls short, and a blind test

> Now the limits, which are important to state clearly.
>
> On the left: on ReMASC and on the real part of 2021 PA, RLS does not reach real-replay training: 34% and 36%, against 14.5% and 26% for ReMASC training. I checked two possible reasons. It is not caused by a text-to-speech speaker in ReMASC's test set. And it is not the speech: RLS built from ReMASC's own genuine recordings still gives 34%. So the gap lies in the device model itself. This matches the curves on slide 19: ReMASC's devices do not look like the simulated loudspeakers.
>
> On the right is ReplayDF, a recent dataset with 109 loudspeaker and microphone setups that I did not use anywhere else, so it is a fully blind test. Against its original studio recordings, RLS has the lowest error of all detectors, 3.8%. When I also pass the genuine recordings through a room and microphone, RLS is level with 2019 PA training. So it does well on the blind test, but this test has its own caveats, and I present it as supporting evidence, not as the main result.

---

## Phase 5b: The complete system (about 6 minutes)

### Divider: Phase 5b

> The last part of the work, suggested at one of our meetings, is to put the detector into a complete speaker verification system and ask which replays actually get through.

### Slide 24: The complete system (SASV)

> In practice, a replay detector does not work alone. It sits next to the speaker verification system. This combination is called spoofing-aware speaker verification, or SASV.
>
> The system works as in the diagram. A recording claims to be some person. First, the ASV system checks whether the voice matches that person. If yes, the replay detector checks whether it is genuine or a replay. Only if both say yes is it accepted.
>
> For the ASV part, I used a pretrained speaker verification model, without any training.
>
> To test this, each test speaker needs genuine recordings and replays of themselves. I checked that all three datasets have enough such speakers. Each test is either a target, the right person speaking; a non-target, a different person; or a spoof, a replay of the right person.
>
> An important point: no threshold uses the test data. Both thresholds are fixed beforehand on separate data, as they would have to be in a real deployment.
>
> The ASV system alone separates people very well, with less than 1% error on 2017. But it accepts 73 to 91% of the replays, because a replay has the right voice. So the replay detector is what decides the security of the system.

### Slide 25: Score distributions of the detectors

> This figure shows why some detectors help and others don't. Each panel shows the scores given to genuine recordings, in blue, and to replays, in orange. Each row is one detector and each column is one test set. Good separation means few errors.
>
> The detector trained on 2019 PA, in the top row, separates the two on its own data, but on the real datasets the two distributions sit on top of each other. The detector trained on 2017, in the middle row, gives almost yes-or-no scores and is confidently wrong on devices it has not seen. The ReMASC detector, at the bottom, keeps the two apart on both real datasets.

### Slide 26: Which replays get through on 2017 V2 Eval

> This is the main result of this part. The table shows what percentage of replays get through the complete system on 2017, for each type of playback device.
>
> Without a detector, 90% of replays get through. With the ReMASC detector, about 20% get through, and with RLS about 25%, while 91 to 94% of the real users are still accepted. The plot on the left shows the same for every possible threshold: the RLS and ReMASC curves almost coincide.
>
> Now look at the device types. Replays through PC speakers and built-in speakers are almost all stopped. But line-output replays, with no loudspeaker, and most headphone replays get through every detector: 83 to 94% and 63 to 79%. These are exactly the replays without the usual loudspeaker colouring. That fits the hypothesis: the detectors respond to loudspeaker colouring, not to replay as such.

### Slide 27: The same system on other corpora

> On the other datasets the picture is more mixed. The table uses the min t-DCF, the standard cost measure for this setting; 1.0 means the detector is no better than having no detector at all.
>
> On ReMASC, the ReMASC detector catches every device type and keeps 81% of real users, but RLS lets 60% of replays through, mostly the headphone replays.
>
> On 2021 PA, every detector rejects a third to a half of the real users. The reason is how that dataset was made: the "genuine" speaker is itself a loudspeaker playing recorded speech, so the genuine recordings also carry loudspeaker colouring. A detector that responds to colouring then rejects them.
>
> The general point is that thresholds fixed on one dataset don't give the same balance on another.
>
> **[short version]** On ReMASC, the ReMASC detector works well and RLS lets the headphone replays through. On 2021 PA, every detector rejects many real users, because there the genuine speaker is itself a loudspeaker.

---

## Summary (about 4 minutes)

### Divider: The paper and summary

> To finish, I will compare with published results and summarise.

### Slide 28: Against published cross-corpus results

> This table compares with published results on the same test sets. On 2017, the best published result I found, using another real replay dataset and also the unlabelled 2017 audio, is 15.6%. ReMASC training gives 15.2% and RLS 14.2%.
>
> To be clear, these numbers are not new as numbers. What is new is reaching them without any replay recordings, only simulated loudspeakers.
>
> On ReMASC, RLS with one microphone is within the range of a recent multi-microphone simulation method. On 2021 PA, the best challenge submission is better than all of my detectors.

### Slide 29: The paper

> This work is written up as a paper with the title "What Replay Detectors Really Learn: Playback-Device Colouring Across Corpora". It has three contributions.
>
> First, what transfers: a controlled study of 135 runs shows that transfer depends on which playback devices are in training, and that 2019 PA's flat replays alone reproduce its failure.
>
> Second, random loudspeaker simulation: training replays from genuine speech alone, which on 2017 is not significantly different from real replays, while a random filter of the same strength is 16 points worse.
>
> Third, which replays get through: in a complete system with all thresholds fixed in advance, line-output and most headphone replays get past every detector.

### Slide 30: Key takeaways

> The main takeaways from the whole project.
>
> One: results on 2019 PA alone are not a reliable guide. Padding and silence gave large gains there that did not transfer at all.
>
> Two: the training replays matter more than the model. No change to the model or training method on 2019 PA came close to what a change of training data did.
>
> Three: detectors learn loudspeaker colouring. The device study, the quality classes, the parts of the simulation and the per-device failures all point the same way.
>
> Four: this colouring can be simulated. On 2017, random simulated loudspeakers are as good as real replays.
>
> Five: the limits are clear. Replays without a loudspeaker get through, and on ReMASC and 2021 PA, real replays are still better training data than the simulation.

### Slide 31: Next steps

> For next steps: richer models of real devices, such as measured loudspeaker responses, to close the gap on ReMASC and 2021 PA. Line-output and headphone replays need cues other than loudspeaker colouring, for example from the second recording chain. Combined training on ReMASC, 2017 and RLS, tested on unseen datasets. A joint score from the speaker verification system and the detector, instead of two separate yes-or-no decisions. And RLS can also be tried on deepfake detectors, since replayed deepfakes are a known problem.

### Thank-you slide

> That is the project. Thank you, and I am happy to take questions.

---

## Glossary (for revision; don't read this out)

- **ASV (automatic speaker verification):** checks whether a voice belongs to the claimed person.
- **Replay attack:** playing a recording of the target person to the ASV system.
- **CM (countermeasure) / replay detector:** decides genuine or replay.
- **SASV:** ASV and CM together.
- **EER (equal error rate):** error at the threshold where wrongly accepted replays equal wrongly rejected genuine clips. 0% is perfect and 50% is chance.
- **pp (percentage points):** the difference between two percentages, for example 15% to 10% is 5 pp.
- **Train / Dev / Eval:** learn / choose settings / final test.
- **In-domain / cross-corpus:** tested on the same dataset as training / on a different one.
- **Transfer:** keeps a low error on a dataset it has never seen.
- **Frequency response / colouring:** how a device boosts or cuts each frequency.
- **Spectrogram / CQT:** a picture of frequency against time. CQT spaces the frequencies like musical notes.
- **CQCC:** hand-made features that summarise the spectrum's shape in 20 numbers per frame.
- **GMM:** a simple probability model of feature vectors.
- **LCNN:** a small CNN that reads the spectrogram like an image.
- **AASIST:** a detector that works on the raw waveform with graph attention.
- **WavLM:** a large speech model pretrained on 94k hours without labels. It has 13 layers.
- **Probe:** a minimal classifier that tests whether a layer contains some information.
- **ECAPA-TDNN:** a speaker-verification network that turns frame features into one vector per recording.
- **Shortcut:** a cue that works only in the training data.
- **Seed:** the random starting point of a training run. We repeat each experiment with 3–5 seeds.
- **Significant:** a paired bootstrap test shows that the difference is unlikely to be chance.
- **RLS:** random loudspeaker simulation, our method.
- **min t-DCF:** the cost of the ASV + CM system. 1.0 means no better than no CM.

---

## Likely questions and short answers

**Why is your CQCC-GMM better than the published baseline?**
> It is a re-implementation, not a new method. The small difference most likely comes from implementation details, such as per-clip normalisation of the features and how the GMM is initialised. I used it only to check my pipeline.

**Why do ECAPA and AASIST transfer from ReMASC but the LCNN and GMM don't?**
> We only observe this; we haven't tested the cause. A likely reason is that the fine, fixed spectrogram lets the LCNN separate ReMASC's few devices by narrow details that don't exist in other datasets. For the GMM, the per-clip normalisation removes much of the constant colouring. WavLM's pretraining on a lot of varied audio may also give a more general description of the recording channel.

**Why the Sony loudspeakers in particular?**
> Each device teaches the detector its own kind of replay. The Sony loudspeakers teach monitors and PC speakers, which make up most of 2017's test replays. We tested whether a simple similarity of frequency response explains which groups get caught, and it doesn't, so we don't claim a precise physical reason.

**What does an EER above 50% mean?**
> The detector's scores are systematically reversed on that dataset: it has learned a cue that points the wrong way there. You can't fix it by flipping the score, because you would need the test labels to know that.

**Is ReplayDF really blind?**
> Yes. None of its setups or speakers was used anywhere in the design or training. RLS was designed using what we learned on 2017, so ReplayDF is the fully blind test. Its acoustic variant uses RLS's own room simulation, which is a caveat, and I mention it.

**Where do the device groups on slide 16 come from?**
> The dataset gives only codes for each device. The device names are in the official 2017 V2 metadata paper. The five groups are my own, by device type, and the codes for each group are listed in the paper.

**Why only one microphone channel of ReMASC?**
> All the other datasets and all the models are single-channel. Using one channel keeps training and testing in the same form and makes the cross-dataset comparison fair.

**Why not just widen the RLS ranges to match ReMASC's devices?**
> We tried that, with bass down to 40 Hz and a treble rise, and it made both ReMASC and 2017 significantly worse. Measured headphone responses didn't help overall either. That is why richer device models are listed as future work.

**Is the RLS result just because it changes the sound strongly?**
> No. A random filter with exactly the same strength, but not shaped like a loudspeaker, was 16 points worse, which is significant. So the shape matters on 2017.
