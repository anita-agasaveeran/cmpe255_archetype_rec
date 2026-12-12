# Archetype Identification and Interpretation

## Overview

Archetypal analysis represents players as a mixture of
different gaming preference profiles. Each player receives
a set of archetype membership weights that sum to one.

Archetype names are determined using the highest-affinity
games and distinctive game tags rather than assigning
predefined labels before training.

## Synthetic Dataset Results

The Synthetic LightGCN Model Contains:

- 1,499 players
- 400 games
- 32-dimensional embeddings
- 4 archetypes
- 82.73% explained variance

The following names are based on the synthetic development
dataset and are provisional until the real dataset is
evaluated.

## Archetype Summary

| Archetype | Name | Dominant Players | Player Share | Mean Weight |
|---|---|---:|---:|---:|
| 1 | Strategy & Simulation Players | 422 | 28.15% | 26.71% |
| 2 | Sports & Puzzle Players | 402 | 26.82% | 26.62% |
| 3 | Horror & Racing Players | 353 | 23.55% | 24.09% |
| 4 | Action & RPG Players | 322 | 21.48% | 22.58% |

## Archetype 1: Strategy & Simulation Players

This archetype is associated with strategy and simulation
games. Its highest-affinity games primarily involve these
two genres.

### Distinctive Tags

| Tag | Tag Lift |
|---|---:|
| Simulation | 3.64 |
| Strategy | 3.64 |
| Singleplayer | 1.26 |

### Representative Games

- Game 398 (Strategy)
- Game 54 (Simulation)
- Game 81 (Simulation)
- Game 373 (Strategy)
- Game 29 (Simulation)

## Archetype 2: Sports & Puzzle Players

This archetype is associated with sports and puzzle games.
Multiplayer games are also overrepresented within its
highest-affinity game profile.

### Distinctive Tags

| Tag | Tag Lift |
|---|---:|
| Sports | 4.36 |
| Puzzle | 3.90 |
| Multiplayer | 1.48 |

### Representative Games

- Game 377 (Sports)
- Game 211 (Sports)
- Game 14 (Sports)
- Game 179 (Puzzle)
- Game 304 (Puzzle)

## Archetype 3: Horror & Racing Players

This archetype is associated with horror and racing games.
Its highest-affinity games show a particularly strong representation of horror titles.

### Distinctive Tags

| Tag | Tag Lift |
|---|---:|
| Horror | 4.15 |
| Racing | 4.09 |
| Singleplayer | 1.09 |

### Representative Games

- Game 165 (Horror)
- Game 346 (Racing)
- Game 92 (Horror)
- Game 260 (Horror)
- Game 134 (Horror)

## Archetype 4: Action & RPG Players

This archetype is associated with role-playing and action
games. Both genres appear prominently among its highest-affinity games.

### Distinctive Tags

| Tag | Tag Lift |
|---|---:|
| RPG | 4.49 |
| Action | 3.75 |
| Singleplayer | 1.09 |

### Representative Games

- Game 188 (RPG)
- Game 328 (RPG)
- Game 299 (Action)
- Game 77 (RPG)
- Game 103 (Action)

## Interpretation Method

Each archetype is analyzed using its top 20 games based
on archetype affinity scores.

Tag lift compares the proportion of games containing a
specific tag within an archetype's highest-affinity games
against the proportion containing that tag in the complete
game catalog.

- Lift greater than 1 indicates overrepresentation.
- Lift equal to 1 indicates proportional representation.
- Lift below 1 indicates underrepresentation.

The dominant archetype of a player is determined by their
largest membership weight. Players can still have membership in multiple archetypes.

## Membership Diversity

The mean normalized membership entropy is 0.5661,
indicating that players generally have a mixture of
archetype preferences.

A normalized entropy of zero represents membership
concentrated in one archetype, while a value of one
represents uniform membership across all archetypes.

## Generated Results

The Synthetic Archetype Analysis Results Are Available In:

`results/archetypes/synthetic/`

### Analysis Files

- archetype_distribution.csv
- archetype_variance.csv
- archetype_top_games.csv
- archetype_tag_lift.csv
- archetype_distinctive_tags.csv
- membership_entropy.csv

### Visualizations

- archetype_variance_explained.png
- archetype_distribution.png
- archetype_mean_weights.png
- archetype_membership_entropy.png
- archetype_corners.png
- archetype_tag_lift.png
- archetype_reconstruction_errors.png

## Limitations

These archetype names and findings are based on synthetic
data and do not represent conclusions about real Steam
players.

The names describe observed game affinity profiles rather
than fixed player identities or personality traits.

Archetype names, membership distributions, and explained
variance must be reevaluated using the final real dataset.

---

## Final Steam Dataset Results

The final tuned LightGCN model contains:

- 56,391 players
- 4,800 games
- 128-dimensional embeddings
- 6 archetypes
- 22.36% explained variance

The final archetype names are based on the highest-affinity
games and distinctive tags from the actual Steam dataset.

### Final Archetype Summary

| Archetype | Name | Player Share | Mean Weight |
|---|---|---:|---:|
| 1 | Indie & Platformer | 17.03% | 17.17% |
| 2 | Online Multiplayer | 16.58% | 16.44% |
| 3 | Casual & Adventure | 19.79% | 17.93% |
| 4 | Action & Story | 21.59% | 19.12% |
| 5 | Simulation & Sandbox | 15.10% | 15.79% |
| 6 | Strategy & RPG | 9.91% | 13.54% |

### Representative Games and Tags

| Archetype | Representative Games | Distinctive Tags |
|---|---|---|
| Indie & Platformer | Super Meat Boy, The Binding of Isaac, FEZ | 2D, Difficult, Platformer |
| Online Multiplayer | Trove, Unturned, Brawlhalla | Free to Play, Multiplayer, Co-op |
| Casual & Adventure | Pyramid Raid, Mind Snares, Draw a Stickman | Casual, Hidden Object, Mystery |
| Action & Story | Tomb Raider, Max Payne 3, BioShock Infinite | Shooter, Atmospheric, Story Rich |
| Simulation & Sandbox | Kerbal Space Program, Cities: Skylines, Prison Architect | Simulation, Sandbox, Building |
| Strategy & RPG | Torchlight II, XCOM, Civilization V | RPG, Fantasy, Character Customization |

### Archetype Selection

Archetype experiments were conducted using 3 to 10 archetypes.

Six archetypes were selected because they produced more
balanced player groups. The smallest group represents
9.91% of players, while the largest represents 21.59%.

Although ten archetypes explained more variance, some
groups contained very few players.

### Conclusion

The final archetypes represent different gaming preferences
within the Steam dataset. Players can belong to multiple
archetypes through their membership weights.

The names provide simple descriptions of these preferences
and are not fixed player categories.

Archetype 3 contains a mixture of game types, so its name
represents a general preference rather than a single genre.

Source: Part B final LightGCN model, seed 0.