# Simulator design notes

The direction for `demo/simulator.html`, and the reason behind each choice. Edit `demo/template.html` and rebuild with
`python scripts/build_simulator.py`; keep these notes in step with the template.

**Direction.** A research instrument: calm and precise, like a lab tool or a figure from the paper. It is shown on a
projector to judges and read up close by the team. Energy is calm, the views vary in layout where their content
differs, and nothing moves unless the presenter starts it.

## Decisions

| Decision | Reason |
|---|---|
| Neutral paper page (`#f1f0eb`) with white panels, hairline edges, no shadows | The charts are the focal point; flat sheets separate content without competing with it. The tooltip is the only raised layer, so it alone has a shadow. |
| **Blue marks the part worth paying for**, in every view | One colour carries one meaning across the whole demo: the questions the large model fixes, the benefit probe, the threshold loss, re-tuning, the score trigger. The presenter can say "watch the blue" anywhere. Blue and orange match the report's figures. |
| Orange is the comparison | The alternative the blue is measured against: the correctness probe, the "both wrong" questions, pooled re-tuning, the fixed schedule. |
| Greys for references and the parts nobody can fix | Perfect and random routers, capability, headroom, the frozen threshold. Two greys at different lightness, both at least 3:1 against the panel. |
| System UI typeface | The page must work offline with no font files; the platform face is built for screen legibility and renders crisply on any presenter laptop. |
| Large tabular numbers in the readouts | The presenter reads these numbers aloud, so they are the second focal point after the chart; one readout per view has a dark outline, the one the finding is about. |
| A "Result" line at the end of each view | The same typographic close in every view (label on the left, one sentence on the right) states the finding with the key numbers in bold, matching the demo script. |
| Buttons in a bank, 44 px tall, 6 px corners; pressed state filled in ink | Easy to hit on a projector remote, a touchpad or a phone; the pressed state does not rely on colour. Panels use 10 px corners, data marks 3 to 4 px. |
| Spacing scale 4, 8, 12, 16, 20, 28 px; smaller on phones | Larger gaps separate views and panels, smaller gaps group a label with its control. |
| Motion only when the presenter presses Play, always pausable | The animation is the data playing out, not decoration. Under reduced-motion settings the stream advances in steps instead. |

## Checks the page must keep passing

- Text contrast at least 4.5:1 and data marks at least 3:1 in both themes (labels inside bars use the darker or
  lighter ink that passes).
- Every control is a native button, slider or disclosure with a visible label, a pointer cursor, a visible focus
  ring and a 44 × 44 px target; the view tabs follow the tab pattern (arrow keys, Home, End).
- Three layout states: wide (chart beside readouts), medium (readouts in a row under the chart) and phone (stacked,
  short tab labels, vertical cascade diagram), with no sideways scrolling at 360 px.
- States: a loading message until the charts are drawn, a message when JavaScript is off, an error panel when the
  page holds no data (for example the unbuilt template), and a message for any selection with no stored runs.
- Every chart has its numbers in a table, so nothing depends on hovering.
