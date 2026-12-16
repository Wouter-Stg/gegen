# Check the goals (and shots)

Shot and goal detection misses some and adds some. To check a match:

1. **List what Gegen found:** the match's shots (`/api/matches/ID` → `shots`, or the Shot review tab) with their times.
2. **Look at each goal.** Contact sheet of frames from a few seconds before to ~60 s after:
   `python tools/sheet.py VIDEO goal.jpg 4120,4124,4128,4132,4140,4160,4180`
3. **The kickoff rule.** After a real goal, the team that conceded kicks off from the centre spot. A goal with no
   kickoff after it is not a goal (a near miss: players with hands on heads, the keeper holding the ball). A kickoff
   with no goal before it means a missed goal: look back from that kickoff.
4. **Find missed goals:** look for every kickoff in the match (players lined up in their own halves, ball on the centre
   spot). The first one of each half is the start; every other one follows a goal.
5. **Outside sources**, if public: the camera maker's highlight tags (Veo's are AI-made and can count near misses as
   goals), the league's result. Match times differ: the downloaded video may skip the half-time break, so line up
   both halves separately (e.g. by the second-half kickoff).
6. **Fix it** in the app's Shot review (confirm, edit, add). Re-importing the match later replaces these edits.

Check the edges too: the first seconds (does the video start at kickoff?), the half-time cut, the last minute.
