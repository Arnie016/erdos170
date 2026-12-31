# What is still owed for ρ > 2.4364
1. **The other 181 rectangles at R = 6091/2500.** First map which close with the published two moments, and which need extra moments. This decides everything after it.
2. **For each hard rectangle:** frequencies, an exact cover, and pieces like these. This rectangle took about an hour on 8 modest cores, solver repairs included, so the count of hard rectangles sets the total. Rectangle 181 has only 9 windows and may need more windows, not just more moments.
3. **An independent second implementation** of the enclosure, window, leaf and cover checks. Today's re-checks share the authors' modules.
4. **The written extension** of the paper's criterion from two moments to several, reviewed by someone other than the author of the code (draft in weekly-b).
5. **Short spans at this R:** the saved script passes; its place in the final argument still needs the same review.
6. **The upper side** stays conditional on the transfer theorem.
