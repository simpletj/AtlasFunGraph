# FunThor 功能问答题库

共 60 题。L1、L2、L3 各 20 题。每道题只使用场景中的目标名称和任务条件。场景 ID 用于加载图，模型回答中的操作实例位置由预测图回查。 [评分答案](ground_truth.json)

## L1 单步定位

| 题号 | 场景 | 英文问题 |
|---|---|---|
| L1-01 | FloorPlan206_physics | How can I turn on the ceiling light? |
| L1-02 | FloorPlan202_physics | How can I open the room door? |
| L1-03 | FloorPlan205_physics | How can I water the houseplant? |
| L1-04 | FloorPlan205_physics | How can I cover the window for privacy? |
| L1-05 | FloorPlan206_physics | How can I turn on the television? |
| L1-06 | FloorPlan1_physics | How can I start brewing coffee in the coffee machine? |
| L1-07 | FloorPlan1_physics | How can I start toasting the bread that is already loaded? |
| L1-08 | FloorPlan1_physics | How can I open the refrigerator to get something cold? |
| L1-09 | FloorPlan1_physics | How can I open the oven door? |
| L1-10 | FloorPlan1_physics | How can I open the microwave to put a bowl inside? |
| L1-11 | FloorPlan1_physics | How can I fill the kettle with water? |
| L1-12 | FloorPlan5_physics | How can I set a heating time and start the microwave? |
| L1-13 | FloorPlan5_physics | How can I slice the loaf of bread? |
| L1-14 | FloorPlan5_physics | How can I cut the tomato into slices? |
| L1-15 | FloorPlan311_physics | How can I open the dresser to get clothes? |
| L1-16 | FloorPlan313_physics | How can I uncover the window to let in daylight? |
| L1-17 | FloorPlan401_physics | How can I start running water into the bathtub? |
| L1-18 | FloorPlan401_physics | How can I clear the blockage in the toilet? |
| L1-19 | FloorPlan422_physics | How can I flush the toilet? |
| L1-20 | FloorPlan321_physics | How can I open the bedroom door? |

## L2 多部件组合

| 题号 | 场景 | 英文问题 |
|---|---|---|
| L2-01 | FloorPlan1_physics | How can I start brewing coffee and toasting bread? The coffee machine and toaster are both ready. |
| L2-02 | FloorPlan1_physics | How can I open both the refrigerator and the oven? |
| L2-03 | FloorPlan1_physics | How can I fill the kettle and start the prepared coffee machine? |
| L2-04 | FloorPlan1_physics | How can I open the microwave for a bowl and start toasting the bread already loaded in the toaster? |
| L2-05 | FloorPlan5_physics | How can I slice the tomato and start reheating the meal already in the microwave? |
| L2-06 | FloorPlan5_physics | How can I open the fridge and get the prepared coffee machine brewing? |
| L2-07 | FloorPlan5_physics | How can I fill the kettle and start the toaster with the bread already loaded? |
| L2-08 | FloorPlan5_physics | How can I turn on the kitchen lights and cut the loaf of bread? |
| L2-09 | FloorPlan202_physics | How can I turn on both the room light and the television? |
| L2-10 | FloorPlan202_physics | How can I open the room door and switch off the television? |
| L2-11 | FloorPlan205_physics | How can I cover the window for privacy and water the houseplant? |
| L2-12 | FloorPlan205_physics | How can I open the door and turn on the room light? |
| L2-13 | FloorPlan206_physics | How can I open the living room door and switch on the television? |
| L2-14 | FloorPlan311_physics | How can I open the dresser and uncover the window? |
| L2-15 | FloorPlan311_physics | How can I switch off the bedroom lights and the television? |
| L2-16 | FloorPlan313_physics | How can I let daylight in through the window and open the room door? |
| L2-17 | FloorPlan321_physics | How can I turn on the bedroom light and cover the window for privacy? |
| L2-18 | FloorPlan401_physics | How can I get water running into the sink and keep splashes inside the bathtub while showering? |
| L2-19 | FloorPlan401_physics | How can I turn on the bathroom light and start the water running into the bathtub? |
| L2-20 | FloorPlan422_physics | How can I open the bathroom door and flush the toilet? |

## L3 分阶段任务

| 题号 | 场景 | 英文问题 |
|---|---|---|
| L3-01 | FloorPlan401_physics | How can I fill the bathtub without splashing water out and stop the flow at the marked level? The tub is uncovered and the water is off. |
| L3-02 | FloorPlan401_physics | How can I clear the toilet blockage and flush only after the bowl drains back to its normal level? |
| L3-03 | FloorPlan422_physics | How can I turn on the bathroom light before clearing the blockage, flush once the bowl drains normally, and switch the light off after the flush finishes? |
| L3-04 | FloorPlan1_physics | How can I fill the kettle to its mark and start the prepared coffee machine only after I have stopped the water? |
| L3-05 | FloorPlan1_physics | How can I have the toast start only after the coffee finishes brewing? The bread is already loaded. |
| L3-06 | FloorPlan1_physics | How can I turn on the kitchen lights for a check inside the cold oven and turn the lights back off when the inspection is finished? |
| L3-07 | FloorPlan1_physics | How can I open the refrigerator for someone to take out a container, then open the microwave once the container is out? |
| L3-08 | FloorPlan5_physics | How can I make toast from a fresh slice and start the coffee when the toast pops up? Someone else will load the slice. |
| L3-09 | FloorPlan5_physics | How can I reheat a prepared snack and start the coffee only after the microwave timer ends? |
| L3-10 | FloorPlan5_physics | How can I start brewing coffee, reheat a meal once the coffee is ready, and turn off the kitchen lights once reheating finishes? |
| L3-11 | FloorPlan5_physics | How can I open the refrigerator only after washing my hands and stopping the sink water? |
| L3-12 | FloorPlan202_physics | How can I turn on the living room light before starting the television, then switch both off when the program ends? |
| L3-13 | FloorPlan205_physics | How can I cover the window before starting the television, then turn the television off and uncover the window once the episode finishes? |
| L3-14 | FloorPlan205_physics | How can I uncover the window to check the houseplant, water it once it is clearly visible, and restore the curtains when I finish? |
| L3-15 | FloorPlan206_physics | How can I start the television, darken the room after the picture appears, and turn the ceiling light back on when viewing is over? |
| L3-16 | FloorPlan311_physics | How can I block window glare before turning on the television, then let daylight back in once the glare has passed so I can continue watching? |
| L3-17 | FloorPlan311_physics | How can I turn on the bedroom lights to get clothes from the dresser, then uncover the window after sunrise and stop using the lights? It is still dark. |
| L3-18 | FloorPlan313_physics | How can I open the bedroom door first, uncover the window, and turn off the room light once there is enough daylight? |
| L3-19 | FloorPlan321_physics | How can I keep the window covered and the light on while getting ready, open the door when my guest arrives, and switch the light off when we leave? |
| L3-20 | FloorPlan422_physics | How can I keep the sink water running while I rinse something, stop the flow when I finish, and switch off the bathroom light before leaving? |
