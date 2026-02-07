"""
Pygame Visualization for Flexible Manufacturing System
"""

import pygame
import numpy as np
import sys


class FMSVisualizer:
    """Pygame-based visualizer for the FMS environment"""
    
    def __init__(self, env, width=1200, height=800):
        self.env = env
        self.width = width
        self.height = height
        
        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Multi-Product Flexible Manufacturing System")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)
        
        # Colors
        self.BLACK = (0, 0, 0)
        self.WHITE = (255, 255, 255)
        self.GRAY = (200, 200, 200)
        self.DARK_GRAY = (100, 100, 100)
        self.GREEN = (0, 200, 0)
        self.RED = (200, 0, 0)
        self.BLUE = (0, 100, 200)
        self.YELLOW = (255, 200, 0)
        self.ORANGE = (255, 150, 0)
        self.PURPLE = (150, 0, 200)
        self.LIGHT_BLUE = (100, 200, 255)
        
        # Product type colors
        self.PRODUCT_COLORS = [
            (255, 100, 100),  # Red-ish
            (100, 255, 100),  # Green-ish
            (100, 100, 255),  # Blue-ish
        ]
        
        # Robot colors
        self.ROBOT_COLORS = [
            (255, 0, 0),      # Red
            (0, 0, 255),      # Blue
            (255, 165, 0),    # Orange
        ]
        
        # Layout calculations
        self.machine_width = 80
        self.machine_height = 60
        self.buffer_radius = 25
        self.robot_radius = 15
        self.source_width = 60
        self.source_height = 80
        self.sink_width = 60
        self.sink_height = 80
        
        # Calculate positions
        self._calculate_positions()
    
    def _calculate_positions(self):
        """Calculate positions for machines, buffers, and other elements"""
        # Linear flow layout: Source -> M1 -> B1 -> M2 -> ... -> MN -> Sink
        self.machine_positions = []
        self.buffer_positions = []
        self.flow_positions = []

        total_nodes = self.env.n_machines + self.env.n_buffers + 2
        margin = 120
        spacing = (self.width - 2 * margin) / max(total_nodes - 1, 1)
        center_y = self.height // 2 + 200

        nodes = []
        nodes.append(("source", 0))
        for m_id in range(self.env.n_machines):
            nodes.append(("machine", m_id))
            if m_id < self.env.n_buffers:
                nodes.append(("buffer", m_id))
        nodes.append(("sink", 0))

        for idx, (kind, ref_id) in enumerate(nodes):
            center_x = margin + idx * spacing
            self.flow_positions.append((center_x, center_y, kind, ref_id))

            if kind == "machine":
                self.machine_positions.append((
                    center_x - self.machine_width // 2,
                    center_y - self.machine_height // 2
                ))
            elif kind == "buffer":
                self.buffer_positions.append((center_x, center_y))
            elif kind == "source":
                self.source_position = (
                    center_x - self.source_width // 2,
                    center_y - self.source_height // 2
                )
            elif kind == "sink":
                self.sink_position = (
                    center_x - self.sink_width // 2,
                    center_y - self.sink_height // 2
                )
        
        # Stats panel position
        self.stats_x = 20
        self.stats_y = 20
    
    def _draw_machine(self, machine_id: int):
        """Draw a single machine"""
        x, y = self.machine_positions[machine_id]
        
        # Determine color based on status
        if self.env.machine_status[machine_id] == 0:
            color = self.RED
        elif self.env.machine_assignment[machine_id] > 0:
            color = self.GREEN
        else:
            color = self.GRAY
        
        # Draw machine rectangle
        pygame.draw.rect(self.screen, color, 
                        (x, y, self.machine_width, self.machine_height))
        pygame.draw.rect(self.screen, self.BLACK, 
                        (x, y, self.machine_width, self.machine_height), 2)
        
        # Draw machine label
        label = self.font.render(f"M{machine_id+1}", True, self.BLACK)
        label_rect = label.get_rect(center=(x + self.machine_width//2, 
                                            y + self.machine_height//2))
        self.screen.blit(label, label_rect)
        
        # Draw product type being processed
        if np.any(self.env.product_on_machine[machine_id]):
            product_type = np.argmax(self.env.product_on_machine[machine_id])
            product_label = self.small_font.render(f"P{product_type+1}", 
                                                   True, self.WHITE)
            self.screen.blit(product_label, (x + 5, y + 5))
        
        # Draw processing time remaining
        if self.env.machine_processing_time_remaining[machine_id] > 0:
            time_label = self.small_font.render(
                f"{int(self.env.machine_processing_time_remaining[machine_id])}m",
                True, self.WHITE
            )
            self.screen.blit(time_label, (x + 5, y + self.machine_height - 20))
    
    def _draw_buffer(self, buffer_id: int):
        """Draw a single buffer"""
        x, y = self.buffer_positions[buffer_id]
        
        # Draw buffer circle
        pygame.draw.circle(self.screen, self.LIGHT_BLUE, (x, y), self.buffer_radius)
        pygame.draw.circle(self.screen, self.BLACK, (x, y), self.buffer_radius, 2)
        
        # Calculate total buffer level (sum across all product types)
        level = int(np.sum(self.env.buffer_levels[buffer_id]))
        capacity = self.env.buffer_capacity
        
        # Draw total buffer level
        level_text = self.font.render(f"{level}/{capacity}", True, self.BLACK)
        level_rect = level_text.get_rect(center=(x, y))
        self.screen.blit(level_text, level_rect)
        
        # Draw buffer label
        label = self.small_font.render(f"B{buffer_id+1}", True, self.BLACK)
        self.screen.blit(label, (x - 15, y - self.buffer_radius - 20))
        
        # Draw product type breakdown below buffer (if any products)
        if level > 0:
            breakdown_y = y + self.buffer_radius + 5
            for p_type in range(self.env.n_product_types):
                p_count = int(self.env.buffer_levels[buffer_id, p_type])
                if p_count > 0:
                    color = self.PRODUCT_COLORS[p_type % len(self.PRODUCT_COLORS)]
                    breakdown_text = self.small_font.render(
                        f"P{p_type+1}:{p_count}", True, color
                    )
                    self.screen.blit(breakdown_text, (x - 20, breakdown_y))
                    breakdown_y += 15
    
    def _draw_robot(self, robot_id: int):
        """Draw a single robot"""
        # Get robot position based on buffer area location
        buffer_area_id = self.env.robot_locations[robot_id]
        
        # Determine position based on buffer area
        if buffer_area_id == 0:
            # At source area
            x, y = self.source_position[0] + self.source_width, self.source_position[1] + 40
        elif buffer_area_id <= self.env.n_buffers:
            # At a buffer
            buffer_id = buffer_area_id - 1
            bx, by = self.buffer_positions[buffer_id]
            # Position robot near the buffer
            offset = robot_id * 30 - 15
            x = bx + offset
            y = by + self.buffer_radius + 30
        else:
            # At sink area
            x, y = self.sink_position[0], self.sink_position[1] + 40
        
        # Determine color based on busy status
        color = self.ROBOT_COLORS[robot_id % len(self.ROBOT_COLORS)]
        if self.env.robot_busy[robot_id]:
            # Pulsing effect when busy
            alpha = 255
        else:
            alpha = 150
        
        # Draw robot circle
        s = pygame.Surface((self.robot_radius*2, self.robot_radius*2))
        s.set_alpha(alpha)
        s.fill(self.WHITE)
        pygame.draw.circle(s, color, (self.robot_radius, self.robot_radius), 
                         self.robot_radius)
        self.screen.blit(s, (x - self.robot_radius, y - self.robot_radius))
        
        # Draw robot outline
        pygame.draw.circle(self.screen, self.BLACK, (x, y), 
                         self.robot_radius, 2)
        
        # Draw robot label
        label = self.small_font.render(f"R{robot_id+1}", True, self.WHITE)
        label_rect = label.get_rect(center=(x, y))
        self.screen.blit(label, label_rect)
        
        # Draw what robot is carrying (if anything)
        if np.any(self.env.robot_carrying[robot_id]):
            prod_type = np.argmax(self.env.robot_carrying[robot_id])
            carry_label = self.small_font.render(f"P{prod_type+1}", True, self.BLACK)
            self.screen.blit(carry_label, (x - 8, y - self.robot_radius - 15))
    
    def _draw_source(self):
        """Draw the raw material source"""
        x, y = self.source_position
        
        # Draw source as a hopper/funnel shape
        pygame.draw.polygon(self.screen, self.ORANGE, [
            (x + self.source_width // 2, y),  # Top center
            (x, y + 20),  # Top left
            (x, y + self.source_height - 20),  # Bottom left
            (x + self.source_width // 2, y + self.source_height),  # Bottom center
            (x + self.source_width, y + self.source_height - 20),  # Bottom right
            (x + self.source_width, y + 20),  # Top right
        ])
        pygame.draw.polygon(self.screen, self.BLACK, [
            (x + self.source_width // 2, y),
            (x, y + 20),
            (x, y + self.source_height - 20),
            (x + self.source_width // 2, y + self.source_height),
            (x + self.source_width, y + self.source_height - 20),
            (x + self.source_width, y + 20),
        ], 2)
        
        # Draw label
        label = self.small_font.render("SOURCE", True, self.BLACK)
        label_rect = label.get_rect(center=(x + self.source_width // 2, 
                                            y + 10))
        self.screen.blit(label, label_rect)
        
        # Draw raw material inventory if tracked
        if self.env.raw_material_inventory is not None:
            # Show inventory for each product type
            inv_y = y + 25
            for p_type in range(self.env.n_product_types):
                inv_count = int(self.env.raw_material_inventory[p_type])
                color = self.PRODUCT_COLORS[p_type % len(self.PRODUCT_COLORS)]
                inv_text = self.small_font.render(
                    f"P{p_type+1}:{inv_count}", True, color
                )
                self.screen.blit(inv_text, (x + 5, inv_y))
                inv_y += 15
        else:
            # Draw raw material indicators (infinite supply)
            for i in range(3):
                circle_y = y + 25 + i * 20
                pygame.draw.circle(self.screen, self.YELLOW, 
                                 (x + self.source_width // 2, circle_y), 5)
    
    def _draw_sink(self):
        """Draw the finished product sink"""
        x, y = self.sink_position
        
        # Draw sink as a container
        pygame.draw.polygon(self.screen, self.PURPLE, [
            (x + self.sink_width // 2, y),  # Top center
            (x + 10, y + self.sink_height),  # Bottom left
            (x + self.sink_width - 10, y + self.sink_height),  # Bottom right
        ])
        pygame.draw.polygon(self.screen, self.BLACK, [
            (x + self.sink_width // 2, y),
            (x + 10, y + self.sink_height),
            (x + self.sink_width - 10, y + self.sink_height),
        ], 2)
        
        # Draw label
        label = self.small_font.render("SINK", True, self.WHITE)
        label_rect = label.get_rect(center=(x + self.sink_width // 2, 
                                            y + self.sink_height - 20))
        self.screen.blit(label, label_rect)
        
        # Draw finished product indicators based on production count
        total_production = int(np.sum(self.env.production_count))
        display_count = min(total_production % 10 + 1, 5)  # Show 1-5 products
        for i in range(display_count):
            circle_y = y + self.sink_height - 35 - i * 8
            pygame.draw.circle(self.screen, self.GREEN, 
                             (x + self.sink_width // 2, circle_y), 4)
    
    def _draw_connections(self):
        """Draw connections between machines and buffers"""
        arrow_size = 8
        for i in range(len(self.flow_positions) - 1):
            x1, y1, kind1, _ = self.flow_positions[i]
            x2, y2, kind2, _ = self.flow_positions[i + 1]

            # Use node centers; offset buffers to their actual y position
            if kind1 == "buffer":
                y1 = self.buffer_positions[self.flow_positions[i][3]][1]
            if kind2 == "buffer":
                y2 = self.buffer_positions[self.flow_positions[i + 1][3]][1]

            pygame.draw.line(self.screen, self.DARK_GRAY, (x1, y1), (x2, y2), 3)

            # Arrow head toward the next node
            pygame.draw.polygon(self.screen, self.DARK_GRAY, [
                (x2, y2),
                (x2 - arrow_size, y2 - arrow_size // 2),
                (x2 - arrow_size, y2 + arrow_size // 2),
            ])
    
    def _draw_stats(self):
        """Draw statistics panel"""
        # Background
        panel_width = 220
        panel_height = 340
        pygame.draw.rect(self.screen, self.WHITE, 
                        (self.stats_x, self.stats_y, panel_width, panel_height))
        pygame.draw.rect(self.screen, self.BLACK, 
                        (self.stats_x, self.stats_y, panel_width, panel_height), 2)
        
        # Title
        title = self.small_font.render("Statistics", True, self.BLACK)
        self.screen.blit(title, (self.stats_x + 10, self.stats_y + 10))
        
        y_offset = 45
        
        # Time step
        time_text = self.small_font.render(
            f"Time: {self.env.current_step} / {self.env.episode_length}",
            True, self.BLACK
        )
        self.screen.blit(time_text, (self.stats_x + 10, self.stats_y + y_offset))
        y_offset += 25
        
        # Raw material inventory
        if self.env.raw_material_inventory is not None:
            raw_mat_title = self.small_font.render("Raw Materials:", True, self.BLACK)
            self.screen.blit(raw_mat_title, (self.stats_x + 10, self.stats_y + y_offset))
            y_offset += 20
            
            for i in range(self.env.n_product_types):
                inv_count = int(self.env.raw_material_inventory[i])
                inv_text = self.small_font.render(
                    f"  P{i+1}: {inv_count}",
                    True, self.PRODUCT_COLORS[i % len(self.PRODUCT_COLORS)]
                )
                self.screen.blit(inv_text, (self.stats_x + 10, self.stats_y + y_offset))
                y_offset += 20
            
            y_offset += 10
        
        # Production count
        prod_title = self.small_font.render("Production:", True, self.BLACK)
        self.screen.blit(prod_title, (self.stats_x + 10, self.stats_y + y_offset))
        y_offset += 20
        
        for i, count in enumerate(self.env.production_count):
            prod_text = self.small_font.render(
                f"  P{i+1}: {int(count)} / {self.env.market_demand[i]}",
                True, self.PRODUCT_COLORS[i % len(self.PRODUCT_COLORS)]
            )
            self.screen.blit(prod_text, (self.stats_x + 10, self.stats_y + y_offset))
            y_offset += 20
        
        y_offset += 10
        
        # Operation sequences
        seq_title = self.small_font.render("Op. Sequences:", True, self.BLACK)
        self.screen.blit(seq_title, (self.stats_x + 10, self.stats_y + y_offset))
        y_offset += 20
        
        for i in range(self.env.n_product_types):
            sequence = self.env.operation_sequences[i]
            seq_str = " → ".join([f"M{m+1}" for m in sequence])
            seq_text = self.small_font.render(
                f"  P{i+1}: {seq_str}",
                True, self.PRODUCT_COLORS[i % len(self.PRODUCT_COLORS)]
            )
            self.screen.blit(seq_text, (self.stats_x + 10, self.stats_y + y_offset))
            y_offset += 20
        
        y_offset += 10
        
        # Machine status
        status_title = self.small_font.render("Machines:", True, self.BLACK)
        self.screen.blit(status_title, (self.stats_x + 10, self.stats_y + y_offset))
        y_offset += 20
        
        operational = np.sum(self.env.machine_status)
        status_text = self.small_font.render(
            f"  Operational: {operational}/{self.env.n_machines}",
            True, self.BLACK
        )
        self.screen.blit(status_text, (self.stats_x + 10, self.stats_y + y_offset))
        y_offset += 20
        
        assigned = np.sum(self.env.machine_assignment > 0)
        assign_text = self.small_font.render(
            f"  Assigned: {assigned}/{self.env.n_machines}",
            True, self.BLACK
        )
        self.screen.blit(assign_text, (self.stats_x + 10, self.stats_y + y_offset))
        y_offset += 25
        
        # Robot status
        robot_title = self.small_font.render("Robots:", True, self.BLACK)
        self.screen.blit(robot_title, (self.stats_x + 10, self.stats_y + y_offset))
        y_offset += 20
        
        busy_robots = np.sum(self.env.robot_busy)
        robot_text = self.small_font.render(
            f"  Busy: {busy_robots}/{self.env.n_robots}",
            True, self.BLACK
        )
        self.screen.blit(robot_text, (self.stats_x + 10, self.stats_y + y_offset))
    
    def _draw_legend(self):
        """Draw legend"""
        legend_x = self.width - 200
        legend_y = self.stats_y
        
        # Background
        pygame.draw.rect(self.screen, self.WHITE, 
                        (legend_x, legend_y, 180, 150))
        pygame.draw.rect(self.screen, self.BLACK, 
                        (legend_x, legend_y, 180, 150), 2)
        
        # Title
        title = self.font.render("Legend", True, self.BLACK)
        self.screen.blit(title, (legend_x + 10, legend_y + 10))
        
        y_offset = 40
        
        # Machine colors
        items = [
            (self.GRAY, "Machine: Idle"),
            (self.GREEN, "Machine: Processing"),
            (self.RED, "Machine: Down"),
            (self.LIGHT_BLUE, "Buffer"),
        ]
        
        for color, text in items:
            pygame.draw.rect(self.screen, color, 
                           (legend_x + 10, legend_y + y_offset, 20, 20))
            pygame.draw.rect(self.screen, self.BLACK, 
                           (legend_x + 10, legend_y + y_offset, 20, 20), 1)
            label = self.small_font.render(text, True, self.BLACK)
            self.screen.blit(label, (legend_x + 35, legend_y + y_offset + 2))
            y_offset += 25
    
    def render(self):
        """Render the current state of the environment"""
        # Clear screen
        self.screen.fill(self.WHITE)
        
        # Draw connections first (background)
        self._draw_connections()
        
        # Draw source and sink
        self._draw_source()
        self._draw_sink()
        
        # Draw buffers
        for i in range(self.env.n_buffers):
            self._draw_buffer(i)
        
        # Draw machines
        for i in range(self.env.n_machines):
            self._draw_machine(i)
        
        # Draw robots
        for i in range(self.env.n_robots):
            self._draw_robot(i)
        
        # Draw statistics
        self._draw_stats()
        
        # Draw legend
        self._draw_legend()
        
        # Update display
        pygame.display.flip()
        self.clock.tick(100)  # 100 FPS for faster visualization
    
    def handle_events(self):
        """Handle Pygame events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    pygame.quit()
                    sys.exit()
                return event.key
        return None
    
    def close(self):
        """Close the visualizer"""
        pygame.quit()
