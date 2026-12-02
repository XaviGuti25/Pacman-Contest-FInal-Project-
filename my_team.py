import random
from collections import deque

from contest.capture_agents import CaptureAgent
from contest.game import Directions
from contest.util import nearest_point, manhattan_distance

CARRY_LIMIT = 6
SCARE_GREEDY = False
CAP_HUNT = False
DOUBLE_DEF = False
ROLE_BEHIND = False
STANDOFF = None
TURTLE_LEAD = None
TURTLE_TIME = 150
TURTLE_BIG = 12
BRAVE_AFTER = 15
PASSIVE = 80
BRAVE_SLACK = 2

DIRS = [(Directions.NORTH, (0, 1)), (Directions.SOUTH, (0, -1)),
        (Directions.EAST, (1, 0)), (Directions.WEST, (-1, 0))]


def create_team(first_index, second_index, is_red,
                first='AttackerAgent', second='DefenderAgent', num_training=0):
    shared = {}
    a = eval(first)(first_index)
    b = eval(second)(second_index)
    a.shared = shared
    b.shared = shared
    return [a, b]


class BaseAgent(CaptureAgent):

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.shared = {}

    def register_initial_state(self, gs):
        CaptureAgent.register_initial_state(self, gs)
        self.start = gs.get_agent_position(self.index)
        walls = gs.get_walls()
        self.width, self.height = walls.width, walls.height
        self.cells = [(x, y) for x in range(self.width) for y in range(self.height) if not walls[x][y]]
        self.neighbors = {}
        for (x, y) in self.cells:
            self.neighbors[(x, y)] = [((x + dx, y + dy), a) for a, (dx, dy) in DIRS
                                      if not walls[x + dx][y + dy]]
        self.mid = self.width // 2
        bx = self.mid - 1 if self.red else self.mid
        self.border = [(bx, y) for y in range(self.height) if not walls[bx][y]]
        self.home_cells = set(c for c in self.cells if self.is_home(c))
        self.away_cells = set(self.cells) - self.home_cells
        self.dead_depth = self.compute_dead_ends()
        self.last_defended = self.get_food_you_are_defending(gs).as_list()
        self.recent_eaten = None
        self.entry = None
        self.entry_ttl = 0
        self.stall = 0
        self.brave = False
        self.stops = 0
        self.mate = [i for i in self.get_team(gs) if i != self.index][0]
        self.opps = sorted(self.get_opponents(gs))
        self.shared.setdefault('beliefs', {})
        for opp in self.opps:
            self.shared['beliefs'][opp] = {gs.get_initial_agent_position(opp): 1.0}
        self.shared['targets'] = {}
        self.shared['mode'] = {}
        self.shared['stall'] = 0
        self.shared['calm'] = 0

    def is_home(self, cell):
        return cell[0] < self.mid if self.red else cell[0] >= self.mid

    def compute_dead_ends(self):
        deg = {c: len(self.neighbors[c]) for c in self.cells}
        removed = set()
        q = deque(c for c in self.cells if deg[c] <= 1)
        while q:
            c = q.popleft()
            if c in removed:
                continue
            removed.add(c)
            for n, _ in self.neighbors[c]:
                if n not in removed:
                    deg[n] -= 1
                    if deg[n] <= 1:
                        q.append(n)
        depth = {c: 0 for c in self.cells if c not in removed}
        q = deque(depth.keys())
        while q:
            c = q.popleft()
            for n, _ in self.neighbors[c]:
                if n not in depth:
                    depth[n] = depth[c] + 1
                    q.append(n)
        for c in self.cells:
            depth.setdefault(c, 0)
        return depth

    def pos(self, gs, index):
        p = gs.get_agent_position(index)
        return None if p is None else nearest_point(p)

    def dist(self, a, b):
        return self.get_maze_distance(a, b)

    def moves_left(self, gs):
        return gs.data.timeleft // 4

    def first_step(self, start, goals, blocked):
        goals = set(goals)
        if not goals or start in goals:
            return None
        prev = {start: None}
        q = deque([start])
        while q:
            c = q.popleft()
            if c in goals:
                while prev[c][0] != start:
                    c = prev[c][0]
                return prev[c][1]
            for n, a in self.neighbors[c]:
                if n not in prev and (n not in blocked or n in goals):
                    prev[n] = (c, a)
                    q.append(n)
        return None

    def update_beliefs(self, gs):
        beliefs = self.shared['beliefs']
        my_pos = self.pos(gs, self.index)
        team = [p for p in (self.pos(gs, i) for i in self.get_team(gs)) if p is not None]
        noisy = gs.get_agent_distances()
        mover = (self.index - 1) % gs.get_num_agents()
        for opp in self.opps:
            p = self.pos(gs, opp)
            if p is not None:
                beliefs[opp] = {p: 1.0}
                continue
            b = beliefs.get(opp, {})
            if opp == mover:
                nb = {}
                for c, w in b.items():
                    opts = [c] + [n for n, _ in self.neighbors[c]]
                    share = w / len(opts)
                    for o in opts:
                        nb[o] = nb.get(o, 0) + share
                b = nb
            is_pac = gs.get_agent_state(opp).is_pacman
            nb = {}
            for c, w in b.items():
                if self.is_home(c) != is_pac:
                    continue
                if any(manhattan_distance(c, t) <= 5 for t in team):
                    continue
                if noisy is not None:
                    w *= gs.get_distance_prob(manhattan_distance(c, my_pos), noisy[opp])
                if w > 0:
                    nb[c] = w
            total = sum(nb.values())
            if total == 0:
                nb = {gs.get_initial_agent_position(opp): 1.0}
            else:
                nb = {c: w / total for c, w in nb.items()}
            beliefs[opp] = nb

    def likely_pos(self, opp):
        b = self.shared['beliefs'].get(opp)
        if not b:
            return None
        return max(b.items(), key=lambda kv: kv[1])[0]

    def track_eaten(self, gs, my_pos):
        defended = self.get_food_you_are_defending(gs).as_list()
        eaten = set(self.last_defended) - set(defended)
        self.last_defended = defended
        if eaten:
            self.recent_eaten = min(eaten, key=lambda f: self.dist(my_pos, f))
        if self.recent_eaten == my_pos:
            self.recent_eaten = None
        return defended

    def enemy_pacmen(self, gs):
        return [o for o in self.opps if gs.get_agent_state(o).is_pacman]

    def lead(self, gs):
        return self.get_score(gs)

    def turtle(self, gs, carrying):
        if TURTLE_LEAD is None or carrying > 0:
            return False
        lead = self.lead(gs)
        return lead >= TURTLE_BIG or (lead >= TURTLE_LEAD and self.moves_left(gs) < TURTLE_TIME) or \
            (lead > 0 and self.moves_left(gs) < 40)

    def choose_action(self, gs):
        self.update_beliefs(gs)
        mode = self.pick_mode(gs)
        self.shared['mode'][self.index] = mode
        my_pos = self.pos(gs, self.index)
        if mode == 'def':
            self.entry = None
            a = self.defend(gs)
        else:
            self.track_eaten(gs, my_pos)
            a = self.attack(gs)
        legal = gs.get_legal_actions(self.index)
        if a not in legal:
            a = random.choice([x for x in legal if x != Directions.STOP] or legal)
        return a

    def defend(self, gs):
        my_pos = self.pos(gs, self.index)
        st = gs.get_agent_state(self.index)
        defended = self.track_eaten(gs, my_pos)
        invaders = [(o, self.pos(gs, o)) for o in self.opps
                    if gs.get_agent_state(o).is_pacman and self.pos(gs, o) is not None]
        blocked = set(self.away_cells) if self.is_home(my_pos) else set()
        scared = st.scared_timer > 0
        mate_def = self.shared['mode'].get(self.mate) == 'def'
        mate_target = self.shared['targets'].get(self.mate) if mate_def else None
        self.shared['targets'][self.index] = None
        if invaders:
            self.recent_eaten = None
            options = [p for o, p in invaders]
            if len(options) > 1 and mate_target in options:
                options = [p for p in options if p != mate_target] or options
            target = min(options, key=lambda p: self.dist(my_pos, p))
            self.shared['targets'][self.index] = target
            if scared:
                for o, inv in invaders:
                    blocked.add(inv)
                    blocked.update(n for n, _ in self.neighbors[inv])
                goals = [c for c in self.home_cells if self.dist(c, target) == 2]
            else:
                a = self.intercept(gs, my_pos, target)
                if a is not None:
                    return a
                goals = [target]
        elif self.recent_eaten is not None:
            goals = [self.recent_eaten]
        else:
            pac_opps = self.enemy_pacmen(gs)
            if pac_opps:
                goals = [p for p in (self.likely_pos(o) for o in pac_opps) if p is not None]
                if len(goals) > 1 and mate_target in goals:
                    goals = [g for g in goals if g != mate_target] or goals
                if goals:
                    goals = [min(goals, key=lambda g: self.dist(my_pos, g))]
                    self.shared['targets'][self.index] = goals[0]
            else:
                opps = self.opps
                if mate_def:
                    opps = [self.opps[0]] if self.index < self.mate else [self.opps[1]]
                guesses = [p for p in (self.likely_pos(o) for o in opps) if p is not None]
                if guesses:
                    e = min(guesses, key=lambda g: min(self.dist(g, b) for b in self.border))
                    goals = [min(self.border, key=lambda b: self.dist(b, e))]
                else:
                    goals = [min(self.border, key=lambda b: sum(self.dist(b, f) for f in defended))]
        a = self.first_step(my_pos, goals, blocked)
        if a is None:
            return self.hold(gs)
        return a

    def intercept(self, gs, my_pos, target):
        best, best_v = None, None
        legal = gs.get_legal_actions(self.index)
        for n, a in [(my_pos, Directions.STOP)] + self.neighbors[my_pos]:
            if a not in legal or not self.is_home(n):
                continue
            if n == target:
                return a
            free = sum(1 for b in self.border if self.dist(target, b) <= self.dist(n, b))
            v = (free, self.dist(n, target), a == Directions.STOP)
            if best_v is None or v < best_v:
                best, best_v = a, v
        return best

    def hold(self, gs):
        my_pos = self.pos(gs, self.index)
        st = gs.get_agent_state(self.index)
        legal = gs.get_legal_actions(self.index)
        invaders = [self.pos(gs, o) for o in self.opps
                    if gs.get_agent_state(o).is_pacman and self.pos(gs, o) is not None]
        options = []
        for n, a in [(my_pos, Directions.STOP)] + self.neighbors[my_pos]:
            if a not in legal or (self.is_home(my_pos) and not self.is_home(n)):
                continue
            if st.scared_timer > 0 and invaders:
                v = min(self.dist(n, i) for i in invaders)
                options.append((v >= 2, -abs(v - 2), a))
            else:
                options.append((True, 0, a))
        if not options:
            return Directions.STOP
        best = max(o[:2] for o in options)
        return random.choice([o[2] for o in options if o[:2] == best])

    def threats(self, gs, my_pos):
        res = []
        for opp in self.opps:
            st = gs.get_agent_state(opp)
            p = self.pos(gs, opp)
            if p is None or st.is_pacman:
                continue
            if st.scared_timer > 3:
                continue
            res.append(p)
        return res

    def enemy_scare(self, gs):
        ts = [gs.get_agent_state(o).scared_timer for o in self.opps if not gs.get_agent_state(o).is_pacman]
        return min(ts) if ts else 0

    def safe_food(self, food, my_pos, threats):
        if not threats:
            return food
        res = []
        for f in food:
            md = self.dist(my_pos, f)
            d = self.dead_depth[f]
            ok = True
            for t in threats:
                gd = self.dist(t, f)
                if (d == 0 and gd <= md) or (d > 0 and gd - d <= md + d + 1):
                    ok = False
                    break
            if ok:
                res.append(f)
        return res

    def brave_food(self, food, my_pos, threats):
        res = []
        for f in food:
            if self.dead_depth[f] > 0:
                continue
            md = self.dist(my_pos, f)
            if all(self.dist(t, f) >= md - BRAVE_SLACK for t in threats):
                res.append(f)
        return res

    def evade(self, gs, threats):
        my_pos = self.pos(gs, self.index)
        legal = gs.get_legal_actions(self.index)
        best, best_v = None, None
        for n, a in [(my_pos, Directions.STOP)] + self.neighbors[my_pos]:
            if a not in legal:
                continue
            td = min([self.dist(n, t) for t in threats], default=99)
            hd = min(self.dist(n, b) for b in self.border)
            v = (min(td, 6), -self.dead_depth[n], -hd, a != Directions.STOP)
            if best_v is None or v > best_v:
                best, best_v = a, v
        return best if best is not None else random.choice(legal)

    def pick_entry(self, gs, my_pos, threats, avoid=None):
        ghosts = list(threats)
        for o in self.opps:
            p = self.likely_pos(o)
            if p is not None and not self.is_home(p) and p not in ghosts:
                ghosts.append(p)
        mate_pos = self.pos(gs, self.mate)
        mate_att = self.shared['mode'].get(self.mate) == 'att'
        close = min([self.dist(my_pos, g) for g in ghosts], default=99) <= 3
        best, best_v = None, None
        for b in self.border:
            cross = [n for n, _ in self.neighbors[b] if not self.is_home(n)]
            if not cross:
                continue
            md = self.dist(my_pos, b)
            if close and md < 5:
                continue
            if avoid is not None and self.dist(avoid, b) < 3:
                continue
            gd = min([self.dist(g, cross[0]) for g in ghosts], default=30)
            v = (gd - md, gd)
            if mate_att and mate_pos is not None:
                v = (v[0] - max(0, 6 - self.dist(mate_pos, b)), gd)
            if best_v is None or v > best_v:
                best, best_v = b, v
        return best

    def attack(self, gs):
        my_pos = self.pos(gs, self.index)
        st = gs.get_agent_state(self.index)
        carrying = st.num_carrying
        food = self.get_food(gs).as_list()
        caps = self.get_capsules(gs)
        threats = self.threats(gs, my_pos)
        blocked = set()
        if st.scared_timer > 0:
            for o in self.opps:
                p = self.pos(gs, o)
                if p is not None and gs.get_agent_state(o).is_pacman:
                    blocked.add(p)
                    blocked.update(n for n, _ in self.neighbors[p])
        for t in threats:
            blocked.add(t)
            blocked.update(n for n, _ in self.neighbors[t])
        blocked = set(c for c in blocked if c in self.away_cells or st.scared_timer > 0)
        home_d = min(self.dist(my_pos, b) for b in self.border)
        ml = self.moves_left(gs)
        threat_d = min([self.dist(my_pos, t) for t in threats], default=99)
        scare = self.enemy_scare(gs)
        mate_att = self.shared['mode'].get(self.mate) == 'att'
        mate_goal = self.shared['targets'].get(('food', self.mate)) if mate_att else None
        self.shared['targets'][('food', self.index)] = None

        if not st.is_pacman and st.scared_timer == 0:
            near_inv = [self.pos(gs, o) for o in self.opps
                        if gs.get_agent_state(o).is_pacman and self.pos(gs, o) is not None]
            near_inv = [p for p in near_inv if self.dist(my_pos, p) <= 2]
            if near_inv:
                a = self.first_step(my_pos, near_inv, self.away_cells)
                if a is not None:
                    return a

        if st.is_pacman or carrying > 0:
            self.stall = 0
        else:
            self.stall += 1
            self.brave = False
        if isinstance(self, AttackerAgent):
            self.shared['stall'] = self.stall
        committed = self.entry is not None and my_pos != self.entry and not st.is_pacman
        if BRAVE_AFTER is not None and carrying == 0 and threats and not committed and \
                (self.stall >= BRAVE_AFTER or (self.brave and st.is_pacman)):
            if threat_d >= 3:
                bf = self.brave_food(food, my_pos, threats)
                if bf:
                    a = self.first_step(my_pos, bf, blocked)
                    if a is not None:
                        self.brave = True
                        return a
            elif st.is_pacman:
                self.brave = False

        if CAP_HUNT and st.is_pacman:
            prey = []
            for o in self.opps:
                ost = gs.get_agent_state(o)
                p = self.pos(gs, o)
                if p is None or ost.is_pacman or ost.scared_timer <= 1:
                    continue
                d = self.dist(my_pos, p)
                if d <= 4 and ost.scared_timer > d + 1:
                    prey.append(p)
            if prey:
                a = self.first_step(my_pos, prey, blocked)
                if a is not None:
                    return a

        greedy = SCARE_GREEDY and scare > home_d + 6
        limit = CARRY_LIMIT
        if greedy:
            limit = 99

        goals = None
        if carrying > 0 and (len(food) <= 2 or ml <= home_d + 6):
            goals = self.border
        elif SCARE_GREEDY and carrying > 0 and 0 < scare <= home_d + 2 and not threats and carrying >= 3:
            goals = self.border
        elif threats and threat_d <= 5 and st.is_pacman:
            safe_caps = [c for c in caps if all(self.dist(my_pos, c) < self.dist(t, c) for t in threats)]
            if safe_caps:
                goals = safe_caps
            elif carrying > 0:
                goals = self.border
            else:
                goals = self.safe_food(food, my_pos, threats) or self.border
        if goals is None and carrying >= limit:
            near = min([self.dist(my_pos, f) for f in food], default=99)
            if not (near == 1 and not threats):
                goals = self.border
        if goals is None:
            sf = self.safe_food(food, my_pos, threats)
            if sf and mate_goal is not None and len(sf) > 1:
                far = [f for f in sf if self.dist(f, mate_goal) > 4]
                if far:
                    sf = far
            if sf:
                self.entry = None
                self.shared['targets'][('food', self.index)] = min(sf, key=lambda f: self.dist(my_pos, f))
                goals = sf
            elif st.is_pacman:
                goals = self.border
            else:
                if self.entry is not None:
                    self.entry_ttl -= 1
                    if my_pos == self.entry or self.entry_ttl <= 0:
                        self.entry = None
                if self.entry is None:
                    self.entry = self.pick_entry(gs, my_pos, threats, avoid=my_pos)
                    self.entry_ttl = 20
                if self.entry is not None and self.entry != my_pos:
                    goals = [self.entry]
                else:
                    goals = self.border

        a = self.first_step(my_pos, goals, blocked)
        if a is None and carrying > 0:
            for alt in ([c for c in caps], self.safe_food(food, my_pos, threats), food):
                if alt:
                    a = self.first_step(my_pos, alt, blocked)
                    if a is not None:
                        break
        if a is None:
            a = self.evade(gs, threats)
        if a == Directions.STOP:
            self.stops += 1
            if self.stops >= 3:
                legal = gs.get_legal_actions(self.index)
                opts = [x for n, x in self.neighbors[my_pos] if x in legal and n not in blocked]
                if opts:
                    a = random.choice(opts)
                    self.stops = 0
        else:
            self.stops = 0
        return a


class AttackerAgent(BaseAgent):

    def pick_mode(self, gs):
        st = gs.get_agent_state(self.index)
        if st.num_carrying > 0:
            return 'att'
        if self.turtle(gs, st.num_carrying):
            return 'def'
        if DOUBLE_DEF and not st.is_pacman and len(self.enemy_pacmen(gs)) == 2:
            return 'def'
        return 'att'


class DefenderAgent(BaseAgent):

    def pick_mode(self, gs):
        st = gs.get_agent_state(self.index)
        enemy_in = len(self.enemy_pacmen(gs)) > 0
        self.shared['calm'] = 0 if enemy_in else self.shared.get('calm', 0) + 1
        if PASSIVE is not None and not enemy_in and self.recent_eaten is None and self.lead(gs) <= 0 \
                and self.moves_left(gs) > 40 and self.shared['calm'] >= PASSIVE:
            return 'att'
        if st.is_pacman and st.num_carrying > 0 and not enemy_in:
            return 'att'
        if ROLE_BEHIND and not enemy_in and self.recent_eaten is None and self.lead(gs) < 0 \
                and self.moves_left(gs) > 30:
            return 'att'
        if STANDOFF is not None and not enemy_in and self.recent_eaten is None and self.lead(gs) <= 0 \
                and self.moves_left(gs) > 30 and (self.shared.get('stall', 0) >= STANDOFF or
                                                 (st.is_pacman and self.shared['mode'].get(self.index) == 'att')):
            return 'att'
        return 'def'
