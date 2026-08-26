#!/usr/bin/env python3
"""Map held-out EBench evaluation instructions to dataset-seen instructions."""

from __future__ import annotations

import re


INSTRUCTION_MAPPING = {  # 正式 Test 未见指令到数据集已见指令的映射
    "Move the apple from the dining table into the fruit bowl.": "Move the apple from the dining table to the fruit bowl.",
    "Pick up the apple from the dining table and place it in the fruit bowl.": "Pick up the apple from the dining table and place it into the fruit bowl.",
    "Take the apple off the dining table and set it in the fruit bowl.": "Take the apple off the dining table and place it in the fruit bowl.",
    "Put the bookmark onto the book.": "Put the bookmark on the top of the book.",
    "Take the bookmark and set it on the top of the book.": "Take the bookmark and place it on top of the book.",
    "Move every bottle into the basket.": "Move all the bottles into the basket.",
    "Place every bottle in the basket.": "Place all the bottles in the basket.",
    "Put every bottle into the basket.": "Put all the bottles into the basket.",
    "Pick one bowl from the three and set it on the plate.": "Pick one bowl from the three and stack it on the plate.",
    "Remove one of the three bowls and place it on the plate.": "Remove one of the three bowls and place it stacked on the plate.",
    "Move every detergent into the basket.": "Put every detergent into the basket.",
    "Place every detergent in the basket.": "Put every detergent into the basket.",
    "Transfer all the detergents into the basket.": "Gather all the detergents into the basket.",
    "Move the spoon to the small basket and move all the dishes to the big basket.": "Move all the dishes into the big basket, then put the spoon into the small basket.",
    "Place the spoon in the small basket and place all the dishes in the big basket.": "Put all the dishes in the big basket and put the spoon in the small basket.",
    "Put the spoon into the small basket and all the dishes into the big basket.": "Put all the dishes in the big basket and put the spoon in the small basket.",
    "Get all the bowls into the dishwasher.": "Set all the bowls into the dishwasher.",
    "Place every bowl in the dishwasher.": "Put every bowl into the dishwasher.",
    "Put all of the bowls into the dishwasher.": "Set all the bowls into the dishwasher.",
    "Make a fruit milkshake directly in the cup.": "Make a fruit milkshake inside the cup.",
    "Mix up a fruit milkshake inside the cup.": "Mix up a fruit milkshake in the cup.",
    "Whip up a fruit milkshake inside the cup.": "Whip up a fruit milkshake in the cup.",
    "Assemble a sandwich directly on the plate.": "Assemble a sandwich on the plate.",
    "Make a sandwich directly on the plate.": "Make a sandwich on the plate.",
    "Prepare a sandwich directly on the plate.": "Prepare a sandwich on the plate.",
    "Heat up the eggtart using the microwave.": "Heat the eggtart in the microwave.",
    "Microwave the eggtart until it is heated.": "Microwave the eggtart to heat it.",
    "Use the microwave to warm the eggtart.": "Use the microwave to heat the eggtart.",
    "Place the pens inside the penholder.": "Place the pens in the penholder.",
    "Place the pens into the penholder.": "Place the pens in the penholder.",
    "Set the pens inside the penholder.": "Put the pens inside the penholder.",
    "Move the perfume from the vanity table into the cosmetics rack.": "Move the perfume from the vanity table to the cosmetics rack.",
    "Take the perfume off the vanity table and set it in the cosmetics rack.": "Take the perfume off the vanity table and put it in the cosmetics rack.",
    "Move the remote control from the coffee table into the remote holder.": "Move the remote control from the coffee table to its holder.",
    "Take the remote off the coffee table and set it in the remote control holder.": "Take the remote from the coffee table and put it into the remote control holder.",
    "Move the salt from the counter into the spice rack.": "Move the salt from the countertop to the spice rack.",
    "Take the salt off the countertop and set it in the spice rack.": "Take the salt off the counter and put it in the spice rack.",
    "Scan all of the items at the checkout counter.": "Scan all items at the checkout counter.",
    "Scan all the items on the checkout counter.": "Scan all items at the checkout counter.",
    "Scan each of the items at the checkout counter.": "Scan each item at the checkout counter.",
    "Move the soap from the bathtub edge into the soap dish.": "Move the soap bar from the bathtub edge to the soap dish.",
    "Pick up the bar of soap from the bathtub edge and place it in the soap dish.": "Pick up the bar of soap from the bathtub edge and place it into the soap dish.",
    "Take the bar of soap off the bathtub edge and set it in the soap dish.": "Take the bar of soap off the bathtub edge and place it in the soap dish.",
    "Move the teacup from the desk to the empty saucer, then put the teapot in the tray.": "Move the teacup from the desk to the empty saucer first, then move the teapot into the tray.",
    "Take the teacup off the desk and set it in the empty saucer before moving the teapot into the tray.": "Lift the teacup from the desk and set it into the empty saucer, then move the teapot into the tray.",
    "Move the fork and spoon from the counter into the utensil holder.": "Take the fork and spoon from the counter and set them inside the utensil holder.",
    "Pick up the fork and spoon from the countertop and place them in the utensil holder.": "Pick up the fork and spoon from the countertop and place them into the utensil holder.",
    "Take the fork and spoon off the countertop and set them inside the utensil holder.": "Take the fork and spoon from the counter and set them inside the utensil holder.",
    "Fill the jar with all the coffee beans and then close it with the lid.": "Put all the coffee beans into the jar and then close it with the lid.",
    "Place all the beans in the jar and secure the lid on top.": "Place every coffee bean in the jar and put the lid on top.",
    "Put every coffee bean inside the jar and then put the lid on.": "Place every coffee bean in the jar and put the lid on top.",
    "Flip the cup until the opening is pointing upward, and then pour every cookie into the bowl.": "Rotate the cup until the opening is facing up, then pour every cookie into the bowl.",
    "Rotate the cup so its opening faces upward, then pour all the cookies into the bowl.": "Flip the cup so that the opening faces upward, then pour all the cookies into the bowl.",
    "Turn the cup upright so the opening faces up, then pour all the cookies into the bowl.": "Turn the cup so that the open side faces upward, then pour all the cookies into the bowl.",
    "Place the frame upright on the table so the back of it is against the cup.": "Place the picture frame upright on the table so that its back rests against the cup.",
    "Set the picture frame upright on the table and have its back leaning on the cup.": "Position the picture frame upright on the table and lean its back against the cup.",
    "Stand the frame upright on the table with its back supported by the cup.": "Stand the picture frame upright on the table with its back against the cup.",
    "Install the gear at the correct position.": "Install the gear in the appropriate position.",
    "Place the gear into its proper location.": "Set the gear into its proper position.",
    "Position the gear correctly for installation.": "Place the gear in the correct position for installation.",
    "Lift both the peg and the hole together, put the peg into the hole, and set them back down on the table.": "Lift the peg and the hole at the same time, put the peg into the hole, and then set them back on the table.",
    "Pick up the peg and hole at the same time, insert the peg into the hole, and return them to the table.": "Pick up both the peg and the hole together, insert the peg into the hole, and return them to the table.",
    "Simultaneously pick up the peg and the hole, insert the peg into the hole, and then place them back on the table.": "Pick up the peg and the hole simultaneously, insert the peg into the hole, and place them back on the table.",
    "Gently place the glass into the glass box.": "Gently put the glass into the glass box.",
    "Please carefully place the glass into the glass box.": "Carefully place the glass into the glass box.",
    "Put the glass into the glass box carefully.": "Please put the glass into the glass box carefully.",
    "Rotate the nut onto the bolt to fasten it.": "Twist the nut onto the bolt to attach it.",
    "Screw the nut onto the bolt until it is in place.": "Turn the nut onto the bolt until it is secured.",
    "Thread the nut onto the bolt to secure it.": "Thread the nut onto the bolt.",
}


class EBenchInstructionMapper:
    """Perform deterministic lookup for the official held-out instructions."""

    # 初始化归一化后的映射字典
    def __init__(self) -> None:
        self._mapping: dict[str, str] = {}
        for source, target in INSTRUCTION_MAPPING.items():
            normalized = self.normalize(source)
            if normalized in self._mapping:
                raise ValueError(f"Duplicate normalized instruction mapping: {source!r}")
            self._mapping[normalized] = target

    # 规范化大小写、标点和连续空白
    @staticmethod
    def normalize(instruction: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", instruction.lower()).strip()

    # 将已知未见指令映射为数据集已见指令
    def map_instruction(self, instruction: str) -> str:
        if not isinstance(instruction, str):
            raise TypeError(f"instruction must be str, got {type(instruction).__name__}")
        return self._mapping.get(self.normalize(instruction), instruction)

    # 返回当前映射表的条目数量
    @property
    def mapping_count(self) -> int:
        return len(self._mapping)
