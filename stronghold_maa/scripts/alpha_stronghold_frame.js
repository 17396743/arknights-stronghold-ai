// Only visible seat data and candidates already deemed legal by the application.
// No game commands, file access, or network are exposed to the encoder.
function makeFrame(raw) {
  const s = JSON.parse(raw);
  const data = TABLES, vocab = VOCAB;
  const reward = s.phase === "promo", coop = s.mode === "coop";
  const candidates = [], originalIndex = [];
  const A = ACTION_TYPE;
  function resolve(card, kind) {
    const table = kind === "chess" ? data.chess : data.items;
    const id = card.chess_id;
    const ref = table[id];
    if (!ref || (kind === "chess" && !!ref.isGolden !== !!card.elite) ||
        !(vocab.key_to_id[kind + ":" + id] > 0)) throw Error("unknown " + kind);
    return ref;
  }
  function inventory(it) {
    const row = resolve(it, "item");
    return {id:it.chess_id, uid:it.uid, kind:"item", tier:row.tier, golden:!!row.isGolden};
  }
  function piece(unit) {
    const row = resolve(unit, "chess");
    return {id:unit.chess_id, uid:unit.uid, kind:"chess", tier:row.tier, sellPrice:row.sellPrice,
            golden:!!unit.elite, items:unit.items.map(inventory)};
  }
  const board = s.board.map(piece), bench = s.bench.map(piece);
  const hand = [...bench, ...Array(Math.max(10 - bench.length, 0)).fill(null)];
  const equip = s.equip_bag.map(inventory);
  const temp = [...equip, ...Array(Math.max(5 - equip.length, 0)).fill(null)];
  const slots = Array(s.shop_slots.length).fill(null);
  for (const card of (reward ? s.promo_choices : s.shop)) {
    const pos = s.shop_slots.indexOf(card.slot);
    if (pos < 0 || slots[pos]) throw Error("bad shop mapping");
    const kind = card.kind === "operator" ? "chess" : "item";
    const row = resolve(card, kind);
    slots[pos] = {id:card.chess_id, kind, price:reward ? 0 : (card.cost ?? card.base_cost ?? row.price ?? row.tier),
                  basePrice:row.price ?? row.tier, frozen:!!s.shop_locked, sold:!!card.bought};
  }
  const disabled = new Set(s.banned_bonds || []);
  const distinct = new Map();
  for (const p of board) {
    for (const bond of data.chess[p.id].bonds || []) {
      if (!distinct.has(bond)) distinct.set(bond, new Set());
      distinct.get(bond).add(data.chess[p.id].baseId || p.id);
    }
  }
  const bonds = [];
  for (const bondId of new Set([...distinct.keys(), ...Object.keys(s.bond_counts || {}), ...Object.keys(s.bonds || {})])) {
    if (!data.bonds[bondId]) continue;
    const count = s.bond_counts?.[bondId] ?? distinct.get(bondId)?.size ?? 0;
    const off = disabled.has(bondId);
    const tiers = data.bonds[bondId].thresholds || [];
    const tier = s.bond_stages?.[bondId] ?? tiers.filter(t => count >= t).length;
    bonds.push({bondId,count,off,tier,active:!off && tier>0,layers:s.bonds?.[bondId] ?? 0});
  }
  const shop = {level:s.level, maxLevel:5, refreshPrice:s.refresh_cost ?? (s.free_refreshes ? 0 : 1),
                freeRefreshes:s.free_refreshes, upgradePrice:s.upgrade_cost ?? 0,
                frozen:!!s.shop_locked, slots:reward ? [] : slots,
                rewardOffer:reward ? {slots,source:"merge",queued:0} : undefined};
  const pub = {round:s.round, bossRound:14, hiddenRound:15, disabledBonds:[...disabled],
               stageId:s.map_id ? "act3autochess_"+s.map_id : undefined, bossId:s.boss_id};
  const priv = {playerId:1, lp:s.hp, funds:s.money, board, hand, shop, bonds,
                canReady:s.legal_actions.some(a=>a.kind==="end_prep"),
                deployCount:board.length, deployCap:s.deploy_cap, temp};
  const ctx = {decisionType:reward ? DECISION_TYPE.REWARD_OFFER : DECISION_TYPE.PREP,
               modeId:s.mode_id ?? (coop ? 7 : 4), duetAvailable:s.allow_link === true,
               prepSteps:s.history?.steps ?? 0};
  const unitIds = new Set([...board,...bench].map(v=>v.uid));
  for (let idx=0; idx<s.legal_actions.length; ++idx) {
    const a = s.legal_actions[idx];
    function add(type, fields={}) { candidates.push({type,...fields}); originalIndex.push(idx); }
    const slot = s.shop_slots.indexOf(reward ? a.index : a.slot);
    if (reward) {
      if (a.kind==="choose_reward" && slots[slot]) add(A.PICK_REWARD,{idx:slot});
    } else {
      switch (a.kind) {
        case "buy_shop": if (slots[slot]) add(A.BUY,{slot}); break;
        case "refresh_shop": add(A.REFRESH); break;
        case "level_up": add(A.LEVEL_UP); break;
        case "toggle_lock_shop": add(A.TOGGLE_FREEZE); break;
        case "sell": if (unitIds.has(a.uid)) add(A.SELL,{uid:a.uid}); break;
        case "end_prep":
          for(let layoutId=0;layoutId<NUM_LAYOUT_VARIANTS;++layoutId) add(A.READY_WITH_LAYOUT,{layoutId});
          break;
      }
    }
  }
  if (!candidates.length) return "null";
  const x = encodeObservation({pub,priv,ctx,candidates,staticData:data,vocab});
  return JSON.stringify({ints:[...x.recInts],floats:[...x.recFloats],ci:[...x.candInts],cf:[...x.candFloats],
                         ctx:[ctx.decisionType,ctx.modeId],index:originalIndex});
}
