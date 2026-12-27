# E10-C8-P · Does overlap between histories explain phase skill?

A diagnostic check after the [primary](PLAN.md) and [mean-flow](MEAN.md) comparisons. Consecutive eight-token windows share seven observations. Remove that overlap by encoding each observed frame **alone**, always at token position zero, using the original weights and frozen eight-frame pilot basis. Do not select new axes or speeds. Use the same 304 validation transitions. Compare physical transverse drift, reverse, mean drift and the original pilot multiplier against stationary phase. This is a sensitivity test, not a new one-frame training experiment.

Independently verify the original eight-token score using native potential differences, patch averages, real periodic interpolation weights and circular angle errors. No new simulation data or training.
